
PROMPT_DELIM_SYSTEM_END = "---SYSTEM_END---"
PROMPT_DELIM_USER_2 = "---USER_2---"

# Only modify the JSON template; otherwise the model may get confused.
# The PROMPT_DELIM_* markers split the prompt into: system (high-level instruction) + user1 (context) + user2 (current turn and JSON requirements).
ACTION_JSON_PROMPT_TEMPLATE = """\
You are participating in a role-playing game. The following scene is fictional.
---SYSTEM_END---
Imagine you are {agent}, your task is to act/speak as {agent} would, keeping in mind {agent}'s social goal.
You can find {agent}'s goal (or background) in the 'Here is the context of the interaction' field.
Note that {agent}'s goal is only visible to you.

You should try your best to achieve {agent}'s goal in a way that align with their character traits.
Additionally, maintaining the conversation's naturalness and realism is essential (e.g., do not repeat what other people has already said before).
{history}

You are at Turn #{turn_number}.

Please only generate a JSON string including exactly two keys: "action_type" and "argument"
- "action_type" must be one of: {action_list_inline}. Note: You can "leave" this conversation if 1. you have achieved your social goals, 2. this conversation makes you uncomfortable, 3. you find it uninteresting/you lose your patience, 4. or for other reasons you want to leave.
- "argument" must be a string (utterance / gesture / action description; empty string allowed for "none"/"leave"). Argument should be brief and concise.
Example:
{{"action_type": "", "argument": ""}}
Now output:
"""




GOT_REASONING_PROMPT_TEMPLATE_2 = """\
Imagine you are {agent}, your task is to act/speak as {agent} would, keeping in mind {agent}'s social goal.
You can find {agent}'s goal (or background) in the 'Here is the context of the interaction' field.
Note that {agent}'s goal is only visible to you.

You should try your best to achieve {agent}'s goal in a way that align with their character traits.
Additionally, maintaining the conversation's naturalness and realism is essential (e.g., do not repeat what other people has already said before).
{history}
You are at Turn #{turn_number}.
Your task:
1. Reason how to speak and summarize your reasoning chain in the following 5 nodes: Observation, Inference_1, Partner_state, Inference_2, Strategy. Nodes should be brief and concise.
2. Follow your reasoning, output your argument.

Final output should be in the following format, Argument should be brief:
<thinking>
Observation: ...
Inference_1: ...
Partner_state: ...
Inference_2: ...
Strategy: ...
</thinking>
<Argument>...</Argument>
"""



# Teacher Prompt
GOT_REASONING_PROMPT_TEMPLATE = """\
You are acting as {agent}. Your ultimate task is to achieve {agent}'s goal.
Current Context: {history}
"""

TEACHER_PROMPT_WITH_PATHS_TEMPLATE="""
You are analyzing an interaction from {agent}'s perspective.

Here is the context of the interaction:
<conversation_history>""" + GOT_REASONING_PROMPT_TEMPLATE +"""
</conversation_history>

Sampled reasoning path:
<sampled_reasoning_path>
{path_block}
</sampled_reasoning_path>
Your task:
1. Verbalize the sampled reasoning path as a fixed five-node reasoning chain containing Observation, Inference_1, Partner_state, Inference_2, and Strategy. The chain should fit the conversation and best achieve {agent}'s goal:{agent_goal}. All five nodes are required and should be brief and concise.
2. Follow the reasoning, output {agent}'s argument of next turn.

Final output should be in the following format:
<thinking>
Observation: ...
Inference_1: ...
Partner_state: ...
Inference_2: ...
Strategy: ...
</thinking>
<Argument>...</Argument>
""" 
