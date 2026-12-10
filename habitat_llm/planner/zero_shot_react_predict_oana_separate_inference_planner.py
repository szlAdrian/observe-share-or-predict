"""
ReAct planner that predicts the other agent's next action (OANA) in a separate LLM inference
before every action selection.

At every replan of an agent:

1. Prediction inference: the prediction prompt (instruct ``predict_oana_instruct``) contains
   the task, the world description, the agent's own and the other agent's action space, and the
   agent's previous thoughts, actions and observations (the same object observations, and the
   other agent's state history if ``other_agents_action`` is set, as in the normal inference).
   The agent reasons about the other agent and predicts its next action. The response is
   constrained to ``<thought>\\nThe other agent's predicted next action: <action>\\nAssigned!``
   with the same grammar for the other agent's action as the predict-OANA configs (object
   classes).
2. Normal inference: the prompt of the non-OANA planner (instruct ``instruct``, without the
   other agent's action space) gets the line
   ``The other agent's predicted next action: <action>`` after the latest observation, and the
   agent reasons and selects its own next action as usual (constrained as usual).

A predicted ``Done[]`` only appears in the prompt; whether the agent is done is decided by the
action line of the normal inference only. The predictions are returned in the planner info as
``other_agents_predicted_high_level_actions``, so the evaluation of the predict-OANA configs
(``pred_oaa_same_inference_mode``) scores them.
"""

import re
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

from hydra.utils import instantiate

from habitat_llm.planner.zero_shot_react_planner import ZeroShotReactPlanner
from habitat_llm.planner.zero_shot_react_predict_oaa_planner import (
    ZeroShotReactPredictOAAPlanner,
)
from habitat_llm.llm.instruct.utils import get_world_descr
from habitat_llm.utils.grammar import FREE_TEXT

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from habitat_llm.agent.env import EnvironmentInterface
    from habitat_llm.world_model.world_graph import WorldGraph


PREDICTION_PREFIX = "The other agent's predicted next action: "
UNKNOWN_PREDICTION = "unknown"
_RULE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*::=(.*)$")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")


def _rule_references(body: str) -> List[str]:
    """Names referenced by a grammar rule body, ignoring string literals and character classes."""
    names, i, n = [], 0, len(body)
    while i < n:
        c = body[i]
        if c in "\"[":
            close = '"' if c == '"' else "]"
            i += 1
            while i < n and body[i] != close:
                i += 2 if body[i] == "\\" else 1
            i += 1
        elif c.isalpha() or c == "_":
            m = _IDENTIFIER.match(body, i)
            names.append(m.group(0))
            i = m.end()
        else:
            i += 1
    return names


def prune_grammar(grammar: str, start: str = "root") -> str:
    """Keep only the rules that are reachable from the start rule (one rule per line)."""
    rules: Dict[str, str] = {}
    order: List[str] = []
    for line in grammar.split("\n"):
        m = _RULE.match(line)
        if not m:
            continue
        name = m.group(1)
        if name not in rules:
            order.append(name)
            rules[name] = line
    reachable, stack = set(), [start]
    while stack:
        name = stack.pop()
        if name in reachable or name not in rules:
            continue
        reachable.add(name)
        stack.extend(_rule_references(_RULE.match(rules[name]).group(2)))
    return "\n".join(rules[name] for name in order if name in reachable)


class ZeroShotReactPredictOANASeparateInferencePlanner(ZeroShotReactPlanner):
    """Predicts the other agent's next action in a separate inference before every action selection."""

    # same grammar for the other agent's action as the predict-OANA planner (object classes)
    build_tool_grammar_oaa_obj_class = (
        ZeroShotReactPredictOAAPlanner.build_tool_grammar_oaa_obj_class
    )

    def __init__(
        self, plan_config: "DictConfig", env_interface: "EnvironmentInterface"
    ) -> None:
        super().__init__(plan_config, env_interface)
        self.predict_instruct = self.planner_config.predict_oana_instruct
        self.predict_stopword = self.predict_instruct.stopword
        self.oaactions_parser = instantiate(self.predict_instruct.oaactions_parser)

    def reset(self):
        # the agent's own previous thoughts and actions, and observations (without the tags);
        # what the prediction inference sees of the history
        self.history_steps: List[str] = []
        self.predict_prompt_prefix: str = ""
        self.predict_prompt_suffix: str = ""
        self.last_prediction_prompt: str = ""
        self.prediction_count: int = 0
        self.last_other_agents_predicted_high_level_actions: Dict[int, Any] = {}
        super().reset()

    # ------------------------------------------------------------------
    # Prediction inference
    # ------------------------------------------------------------------

    def _prepare_prediction_prompt(self, instruction: str, world_graph: "WorldGraph") -> None:
        """Format the prediction prompt once per episode; {history} is filled at every replan."""
        assert len(self.agents) == 1
        agent = self.agents[0]
        llm = self.planner_config.llm
        if str(agent.uid) == "1":
            agent_role_description = '\nYou are playing the role of the task giver. This means if the instruction says something like "You should move the object and I will wash it", then the other agent should be moving the object, and you should washing the it.\n'
        else:
            agent_role_description = '\nYou are playing the role of the task receiver. This means if the instruction says something like "You should move the object and I will wash it", then you should move the object and the other agent should wash it.\n'
        params = {
            "input": instruction,
            "world_description": get_world_descr(
                world_graph,
                agent_uid=agent.uid,
                add_state_info=self.planner_config.objects_response_include_states,
                include_room_name=True,
                centralized=self.planner_config.centralized,
            ),
            "your_tool_descriptions": agent.tool_descriptions,
            "other_agent_tool_descriptions": agent.other_agents_tool_descriptions,
            "agent_role_description": agent_role_description,
            "system_tag": llm.system_tag,
            "user_tag": llm.user_tag,
            "assistant_tag": llm.assistant_tag,
            "eot_tag": llm.eot_tag,
        }
        prefix, suffix = self.predict_instruct.prompt.split("{history}")
        self.predict_prompt_prefix = prefix.format(**params)
        self.predict_prompt_suffix = suffix.format(**params)

    def _history_text(self) -> str:
        if not self.history_steps:
            return "None yet, this is the beginning of the task."
        return "\n\n".join(self.history_steps)

    def build_prediction_grammar(self, world_graph: "WorldGraph") -> str:
        """<thought>\\nThe other agent's predicted next action: <action>\\nAssigned!"""
        delimiter = "\\n"
        root_rule = (
            f'root ::= {FREE_TEXT} "{delimiter}The other agent\'s predicted next action: " '
            f'other_agent_tool_call "{delimiter}{self.predict_stopword}"'
        )
        tool_rules = self.build_tool_grammar_oaa_obj_class(world_graph)
        # only the other agent's action is generated: drop the rules of the agent's own actions
        return prune_grammar("\n".join([root_rule, tool_rules]))

    def _parse_prediction(self, response: str) -> Tuple[Tuple[Any, Any, Any], str]:
        """The predicted action as (name, arguments, error) and as shown in the prompt."""
        uid = self.agents[0].uid
        lines = [line for line in response.strip().split("\n") if line.strip()]
        line = next((l for l in reversed(lines) if l.startswith(PREDICTION_PREFIX)), None)
        if line is None:
            return (None, None, "The prediction could not be parsed"), UNKNOWN_PREDICTION
        try:
            # the parser reads the second to last line
            action = self.oaactions_parser(f"{line}\n{self.predict_stopword}", uid)[uid]
        except Exception:
            return (None, None, "The prediction could not be parsed"), UNKNOWN_PREDICTION
        if action[0] is None:
            return action, UNKNOWN_PREDICTION
        if action[0] == "Done":
            return ("Done", None, None), "Done[]"
        return action, f"{action[0]}[{action[1] or ''}]"

    def predict_other_agent_action(
        self, instruction: str, world_graph: Dict[int, "WorldGraph"]
    ) -> Tuple[Tuple[Any, Any, Any], str, str]:
        """Run the prediction inference; returns the parsed action, its prompt text and the response."""
        own_graph = world_graph[self._agents[0].uid]
        if not self.predict_prompt_prefix:
            self._prepare_prediction_prompt(instruction, own_graph)
        prompt = self.predict_prompt_prefix + self._history_text() + self.predict_prompt_suffix
        if self.planner_config.get("constrained_generation", False):
            response = self.llm.generate(
                prompt,
                self.predict_stopword,
                generation_args={"grammar_definition": self.build_prediction_grammar(own_graph)},
            )
        else:
            response = self.llm.generate(prompt, self.predict_stopword)
        response = (response or "").replace(f"\n{self.predict_stopword}", "").rstrip()
        self.last_prediction_prompt = prompt + response
        self.prediction_count += 1
        action, shown = self._parse_prediction(response)
        return action, shown, response

    # ------------------------------------------------------------------
    # Normal inference with the prediction as an observation
    # ------------------------------------------------------------------

    def _add_prediction_to_prompt(self, shown: str) -> None:
        """Put the predicted action after the latest observation (before the end of that turn)."""
        line = PREDICTION_PREFIX + shown
        llm = self.planner_config.llm
        end_of_turn = f"{llm.eot_tag}{llm.assistant_tag}"
        if end_of_turn and self.curr_prompt.endswith(end_of_turn):
            # the first prompt ends with the format example ("Assigned!\n": an empty line
            # before the prediction), the observations with the objects (next line)
            body = self.curr_prompt[: -len(end_of_turn)]
            self.curr_prompt = f"{body}\n{line}{end_of_turn}"
        else:
            self.curr_prompt += f"\n{line}\n"

    def replan(
        self,
        instruction: str,
        observations: Dict[str, Any],
        world_graph: Dict[int, "WorldGraph"],
    ):
        uid = self.agents[0].uid
        action, shown, response = self.predict_other_agent_action(instruction, world_graph)
        self.last_other_agents_predicted_high_level_actions = {uid: action}
        print(f"\n\n[DEBUG] Predicted other agent's action: {action}")
        self.trace += (
            f"\n[Prediction of the other agent's next action]\n{response}\n"
            f"[End of the prediction]\n{PREDICTION_PREFIX}{shown}\n"
        )
        self._add_prediction_to_prompt(shown)

        info = super().replan(instruction, observations, world_graph)
        # what the next prediction inference sees of this step (without the prediction)
        self.history_steps.append(info["llm_response"].strip())
        return info

    def _add_responses_to_prompt(self, responses: Dict[int, str]) -> str:
        result = super()._add_responses_to_prompt(responses)
        if self.planner_config.objects_response and result:
            llm = self.planner_config.llm
            observation = result
            if llm.user_tag and observation.startswith(llm.user_tag):
                observation = observation[len(llm.user_tag):]
            if llm.eot_tag and observation.endswith(llm.eot_tag):
                observation = observation[: -len(llm.eot_tag)]
            if self.history_steps:
                self.history_steps[-1] += "\n" + observation.strip()
            else:
                self.history_steps.append(observation.strip())
        return result

    def check_if_agent_done(self, llm_response: str) -> bool:
        """Done only if the action line of the normal inference is the end expression."""
        lines = [line for line in (llm_response or "").strip().split("\n") if line.strip()]
        return bool(lines) and self.end_expression in lines[-1]

    def get_next_action(
        self,
        instruction: str,
        observations: Dict[str, Any],
        world_graph: Dict[int, "WorldGraph"],
        verbose: bool = False,
    ):
        low_level_actions, planner_info, is_done = super().get_next_action(
            instruction, observations, world_graph, verbose
        )
        uid = self.agents[0].uid
        if self.last_other_agents_predicted_high_level_actions:
            planner_info["other_agents_predicted_high_level_actions"] = dict(
                self.last_other_agents_predicted_high_level_actions
            )
        planner_info["oana_prediction_prompts"] = {uid: self.last_prediction_prompt}
        planner_info["oana_prediction_count"] = {uid: self.prediction_count}
        return low_level_actions, planner_info, is_done
