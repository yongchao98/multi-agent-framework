"""Scripted stand-in for the OpenAI chat API of the four frameworks. No language model is involved.

It recognises the role from the prompt and answers with the shortest dialogue that the prompts allow:
  central planner     the plan of docker/planners.py
  DMAS, HMAS-1 agent  proposes its own action and "PROCEED"; the last one says "EXECUTE" and the plan
  HMAS-2 agent        "I Agree", or an objection when the plan leads to a collision
Modes: "good" as above; "idle" (empty plans), "impossible" (an action that is not available), "collide" (every
plan collides if it can) and "flawed" (the first plan of the central planner collides, its second is good).
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import planners
import tiktoken

CONTEXT = 8192  # tokens of gpt-4-0613
PLANNER = {"boxnet1": planners.boxnet1, "boxnet2": planners.boxnet2,
           "boxlift": planners.boxlift, "warehouse": planners.warehouse}
COLLISION = {"boxnet2": planners.boxnet2_collision, "warehouse": planners.warehouse_collision}
COLLIDES = {"boxnet2": planners.boxnet2_collides, "warehouse": planners.warehouse_collides}
IMPOSSIBLE = {"boxnet1": {"Agent[0.5, 0.5]": "move(box_black, target_black)"},
              "boxnet2": {"Agent[0.5, 0.5]": "move(box_black, target_black)"},
              "boxlift": {"box[99.5V]": "agent[1.0W]"},
              "warehouse": {"agent0": "fly away"}}


def environment(prompt):
    if "in total" in prompt and "tracks" in prompt:
        return "warehouse"
    if "box[1.4V]" in prompt:
        return "boxlift"
    return "boxnet2" if "corners" in prompt else "boxnet1"


def reply(messages, mode):
    users = [m["content"] for m in messages if m["role"] == "user"]
    prompt, name = users[0], environment(users[0])
    if "current action plan is: {" in prompt:
        plan = json.loads(prompt.rsplit("current action plan is: {", 1)[1].split("}.", 1)[0])
        if name in COLLIDES and COLLIDES[name](prompt, plan):
            return "I object: this plan makes two items collide in the next step."
        return "I Agree"
    if mode == "idle":
        plan = {}
    elif mode == "impossible":
        plan = IMPOSSIBLE[name]
    elif mode == "collide" or (mode == "flawed" and len(users) == 1):
        plan = COLLISION[name](prompt) or PLANNER[name](prompt)
    else:
        plan = PLANNER[name](prompt)
    if "The previous dialogue history is: {" not in prompt:
        return json.dumps(plan)
    own = next(cell for cell, is_own, _, _ in planners.cells(prompt) if is_own)
    dialogue = prompt.rsplit("The previous dialogue history is: {", 1)[1].split("Think step-by-step", 1)[0]
    if "The initial plan is: {" in prompt:
        first = json.loads(re.search(r"Central Planner: ({.*})", dialogue)[1])
        due = set(first)
    else:
        due = {planners.agent(cell) for cell, *_ in planners.cells(prompt)}
    spoken = set(re.findall(r"^\[?(Agent\[[\d.]+, [\d.]+\]): ", dialogue, re.M)) | {planners.agent(own)}
    if due <= spoken:
        return "EXECUTE\n" + json.dumps(plan)
    return f"I propose {plan.get(planners.agent(own), 'no action')} for {planners.agent(own)}. PROCEED"


def serve(state):
    """Start the server on a free local port and return its base URL. state: mode, context, record (list)."""
    encoding = tiktoken.get_encoding("cl100k_base")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            size = sum(len(encoding.encode(m["content"])) for m in request["messages"])
            if size > state.get("context", CONTEXT):
                self.send(400, {"error": {"message": "maximum context length exceeded", "code":
                                          "context_length_exceeded", "type": "invalid_request_error"}})
                return
            answer = reply(request["messages"], state["mode"])
            if state.get("record") is not None:
                state["record"].append({"messages": request["messages"], "answer": answer})
            self.send(200, {"id": "scripted", "object": "chat.completion", "created": 0, "model": "scripted",
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": answer}}]})

        def send(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            """Keep the demo output short."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1"
