import json
from typing import BinaryIO


def send_message(stream: BinaryIO, message: dict) -> None:
    stream.write((json.dumps(message) + "\n").encode("utf-8"))
    stream.flush()


def read_message(stream: BinaryIO) -> dict:
    line = stream.readline()
    if not line:
        raise EOFError("The peer closed the connection.")
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("Expected a JSON object.")
    return message
