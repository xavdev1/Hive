import json
from typing import BinaryIO
from numpy.lib.format import write_array,read_array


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


def send_arrays(stream, message_type, arrays):

    # tell the worker what job it is and how many arrays are coming
    send_message(stream, {"type": message_type, "count": len(arrays)})

    # send each array in ordeer
    for array in arrays:
        write_array(stream, array, allow_pickle=False)

    # send any bytes still in the buffers
    stream.flush()


def read_arrays(stream, count):

    # read the number of arrays the header promised
    return [read_array(stream,allow_pickle=False) for _ in range(count)]