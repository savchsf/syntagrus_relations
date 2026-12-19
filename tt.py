import json
import os

pipe_p="/tmp/the_pipe"

if not os.path.exists(pipe_p):
    os.mkfifo(pipe_p)

with open('err_requests.json',encoding='utf-8') as f:
    requests=json.load(f)

for request in requests:
    #print(request)
    request=json.dumps(request)
    with open(pipe_p,"w",encoding="utf-8") as pipe:
        #request='stop'
        pipe.write(request)
        pipe.flush()
        print("sent json")
