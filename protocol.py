import json
import zlib
from typing import BinaryIO
from io import BytesIO
from numpy.lib.format import write_array,read_array


def send_message(stream: BinaryIO, message: dict) -> None:
    stream.write((json.dumps(message) + "\n").encode("utf-8"))
    stream.flush()


def read_message(stream: BinaryIO) -> dict:
    line = stream.readline()
    if not line:
        raise EOFError("The peer closed the connection")
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("Expected a JSON object")
    return message


def send_arrays(stream, message_type, arrays, *, compress=False):
    header = {"type": message_type, "count": len(arrays)}

    # if the compress is true
    if compress:
        # collects the arrray bytes in memory so we can compress them together 
        destination = BytesIO()
    # if the option is false!
    else:
        # send the header first then write the arrays staright to connection
        send_message(stream, header)
        destination = stream
        
    # send each array in ordeer
    for array in arrays:
        write_array(destination, array, allow_pickle=False)

    if compress:
        payload = zlib.compress(destination.getvalue(), level=1)

        # tell the reciver exactly how much bytes to read
        header["compressed_size"] = len(payload)
        send_message(stream, header)
        stream.write(payload)


    # send any bytes still in the buffers
    stream.flush()


def read_arrays(stream, count, *, compressed_size=None):

    # the header only has a compressed size when compression was used
    if compressed_size is not None:

        if type(compressed_size) is not int or compressed_size < 1:
            raise ValueError("Inavild compressed message size!")

        payload = stream.read(compressed_size)


        # catch a connection taht closed before all the bytes arrived
        if len(payload) != compressed_size:
            raise EOFError("Connection closed before the message finished :(")

        # unpack the orginal bytes and read them like a file in memory
        stream = BytesIO(zlib.decompress(payload))

    # read the number of arrays the header promised
    return [read_array(stream,allow_pickle=False) for _ in range(count)]