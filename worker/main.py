import socket

from protocol import read_message, send_message

CONTROLLER_IP = "127.0.0.1"
PORT = 5050

# Connect once Keeping this outside the loop lets us reuse the connection
with socket.create_connection((CONTROLLER_IP, PORT)) as connection:

    with connection.makefile("rwb") as stream:

        print(f"Connected to controller at {CONTROLLER_IP}:{PORT}")

        while True:
            try:
                # Wait here until the controller sends this worker a job
                task = read_message(stream)

            except EOFError:
                print("Controller closed the session.")
                break

            # If the controller sent {"numbers": [1, 3]}, this worker computes 4
            numbers = task["numbers"]
            result = sum(numbers)

            print(f"Adding {numbers} = {result}")

            # The controller reads the exact key "result" from this reply
            send_message(stream, {"result": result})
            # The loop now returns to read_message() and waits for another job