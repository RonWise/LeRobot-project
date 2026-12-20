"""Length-framed local RPC; every byte read/write shares one monotonic deadline."""
import hashlib,json,socket,struct,time
MAX_MESSAGE=4*1024*1024

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def remaining(deadline):
    value=deadline-time.monotonic()
    if value<=0:raise TimeoutError('planning request deadline exceeded')
    return value

def send(sock,value,deadline):
    data=json.dumps(value,separators=(',',':'),allow_nan=False).encode()
    if len(data)>MAX_MESSAGE:raise ValueError('RPC payload too large')
    view=memoryview(struct.pack('!I',len(data))+data)
    while view:
        sock.settimeout(remaining(deadline));n=sock.send(view)
        if not n:raise EOFError('worker socket closed during send')
        view=view[n:]

def receive(sock,deadline):
    def exact(n):
        chunks=[]
        while n:
            sock.settimeout(remaining(deadline));chunk=sock.recv(n)
            if not chunk:raise EOFError('worker socket closed during receive')
            chunks.append(chunk);n-=len(chunk)
        return b''.join(chunks)
    size=struct.unpack('!I',exact(4))[0]
    if not 0<size<=MAX_MESSAGE:raise ValueError('invalid RPC payload size')
    return json.loads(exact(size))
