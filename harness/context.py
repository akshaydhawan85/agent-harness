"""Keep the conversation inside a size budget without breaking tool-call pairing."""
import copy


def trim(messages: list, keep_last: int = 12) -> list:
    """Return a copy: the original task plus the most recent messages, starting on an assistant turn so every
    toolResult is still preceded by the toolUse it answers."""
    if len(messages) <= keep_last + 1:
        return messages
    tail = messages[-keep_last:]
    while tail and tail[0]["role"] != "assistant":
        tail = tail[1:]
    first = copy.deepcopy(messages[0])
    first["content"].append({"text": "[Earlier steps were omitted to save space.]"})
    return [first] + tail
