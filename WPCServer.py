import sys
import win32pipe, win32file, pywintypes
import time
import struct
import json

class WPCServer:
    def __init__(self, pipe_name: str):
        self.pipe = win32pipe.CreateNamedPipe(
        pipe_name,
        win32pipe.PIPE_ACCESS_DUPLEX,
        win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_READMODE_MESSAGE | win32pipe.PIPE_WAIT,
        1, 16*1024, 16*1024,
        0,
        None)

    def run_loop(self, model, stop_word = '__QUIT__'):
        self.model = model
        log_file = open("log_file.txt", "w", encoding='utf-8')
        bad_reqs = []
        try:
            print("waiting for client")
            win32pipe.ConnectNamedPipe(self.pipe, None)
            print("got client")
            while True:
                resp = win32file.ReadFile(self.pipe, 16 * 1024)
                r = resp[0]
                if r != 0:
                    print("Error reading request")
                    continue
                req = resp[1].decode("utf-8")
                #print(req)
                if req == stop_word:
                        break;
                request_obj = json.loads(req)
                #print(f"request={req}")
                try:
                    res = self.model.one_request(request_obj)
                #print(
                    log_file.write(
                        f"The probability of words {res[1]} and {res[2]}'s dependency to be {res[3]} is {res[0]:5f}. Predicted class is {res[4]}")
                    log_file.write('\n')
                except:
                    bad_reqs.append(request_obj)

                # print(f"writing message {probe}")
                # convert to bytes
                # some_data = str.encode(f"{count}")
                some_data = struct.pack('f', res[0])
                win32file.WriteFile(self.pipe, some_data)
                #responce = {"probe": res[0], "rel": res[4], "rel2": res[3], "mainWord": res[1], "depWord": res[2]}
                #some_data = json.dumps(responce)
                #win32file.WriteFile(self.pipe, some_data.encode('utf-8'))
            print("finished now")

        finally:
            win32file.CloseHandle(self.pipe)
            with open("err_requests.json", "w", encoding='utf-8') as f:
                json.dump(bad_reqs, f, indent=2, ensure_ascii=False)
            log_file.close()
            #print(f"Model statistics: total={model.total}")
            print("WPCServer Finished")




