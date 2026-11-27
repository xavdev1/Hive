import socket
import argparse
from contextlib import ExitStack
from protocol import read_message, send_message

PORT = 5050
numbers = [1, 2, 3, 4, 5, 6]

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=1)
args = parser.parse_args()

if args.workers < 1:
    parser.error("Choose at least one worker")



with socket.create_server(("0.0.0.0", PORT)) as server, ExitStack() as connections:
    workers = []



    for index in range(args.workers):
        print(f"Waiting for worker {index + 1}")

        connection, address = server.accept()
        connections.enter_context(connection)
        stream = connections.enter_context(connection.makefile("rwb"))
        chunk = numbers[index::args.workers]

        print(f"Sending {chunk} to worker {index +1} at {address[0]}")
        send_message(stream, {"numbers": chunk})
        workers.append(stream)

    total = 0

    for worker_id, stream in enumerate(workers, start=1):
        reply = read_message(stream)
        print(f"Worker {worker_id} returned {reply['result']}")
        total += reply["result"]

    print(f"Total: {total}")