import socket
import argparse
from contextlib import ExitStack
from protocol import read_message, send_message

# Da port
PORT = 5050

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=1)
args = parser.parse_args()

if args.workers < 1:
    parser.error("Choose at least one worker")



with socket.create_server(("0.0.0.0", PORT)) as server, ExitStack() as connections:
    workers = []

    # This loops runs once per worker before we ask for any numbers
    for worker_id in range(1, args.workers + 1):
        print(f"Waitng for worker {worker_id}")


        # accept() wait here until a worker connects
        # connection is the socket for that worker | address[0] is its IP
        connection, address = server.accept()
        connections.enter_context(connection)
        connection.settimeout(30.0)

        # "rwb" gives us a stream that can read and write bytes.
        stream = connections.enter_context(connection.makefile("rwb"))
        workers.append(stream)
        print(f"Worker {worker_id} connected from {address[0]}")

    while True:
        entry = input("Numbers to add: ") .strip()

        # if no response break out of the loop
        if not entry:
            break

        try:
            # Turn the input into a list 
            numbers = [float(value) for value in entry.split()]

        except ValueError:
            print("Need to add spaces between")
            continue # puts you back into the input

        # for example if theres 4 workers and two numbers there should be only 1 worker
        worker_count = max(1, len(numbers) // 2)
        active = workers[:worker_count]

        # Send every assiagment before we start waiting for replis
        for index, stream in enumerate(active):

            # if there list is [1,2,3,4] to add the two workers will add [1,3] and [2,3]
            chunks = numbers[index::len(active)]
            print(f"sending {chunks} to worker {index + 1}")
            send_message(stream, {"numbers": chunks})


        total = 0

        for worker_id, stream in enumerate(active, start=1):
            try:
                reply = read_message(stream)
            except TimeoutError:
                raise SystemExit(
                    f"Worker {worker_id} timed out while sending its result."
                ) from None

            print(f"Worker {worker_id} returned {reply['result']}")
            total += reply["result"]

        print(f"Total: {total}")
