import socket

from protocol import read_message, send_message

CONTROLLER_IP = "127.0.0.1"
PORT = 5050

with socket.create_connection((CONTROLLER_IP, PORT)) as connection:
    with connection.makefile("rwb") as stream:
        task = read_message(stream)
        numbers = task["numbers"]
        result = sum(numbers)

        print(f"Adding {numbers} = {result}")
        send_message(stream, {"result": result})