import pywintypes
import win32file
import win32pipe

import json

PIPE_NAME = r"//./pipe/wpc_gengine"
BUFFER_SIZE = 65536


def run_client():
    print(f"Подключение к {PIPE_NAME}...")
    try:
        win32pipe.WaitNamedPipe(PIPE_NAME, 5000)
        handle = win32file.CreateFile(
            PIPE_NAME,
            win32file.GENERIC_READ | win32file.GENERIC_WRITE,
            0,
            None,
            win32file.OPEN_EXISTING,
            0,
            None,
        )
    except pywintypes.error as e:
        print(f"Не удалось подключиться к каналу: {e}")
        return

    try:
        win32pipe.SetNamedPipeHandleState(
            handle, win32pipe.PIPE_READMODE_MESSAGE, None, None
        )
        print("Подключено!")
        fname = r"C:\Users\igolo\Desktop\OurProjects\GrammarEngineGit\gshell\reqs-4.json"
        with open(fname, encoding='utf-8') as f:
            reqs =json.load(f)
            for req in reqs:
                str = json.dumps(req)
                win32file.WriteFile(handle, str.encode("utf-8"))
                _, responce = win32file.ReadFile(handle, BUFFER_SIZE)
                responce = json.loads(responce)
                #print(f"Ответ сервера: {responce.decode('utf-8')}")
                print(f"Ответ сервера: {responce}")
    finally:
        win32file.CloseHandle(handle)


if __name__ == "__main__":
    run_client()
