"""Export the recorded SUMO walkthrough using Chrome WebCodecs and a local WebM mux."""
import http.server,os,shutil,struct,subprocess,tempfile,time
from pathlib import Path
out=Path("results/final")
extra=r"""
<script>
async function encode(){
const v=document.createElement('canvas');v.width=1440;v.height=900
const c=v.getContext('2d'),parts=[]
function text(t,x,y,size,color='#eef6ff',weight=400){
 c.font=weight+' '+size+'px Arial';c.fillStyle=color;c.fillText(t,x,y)
}
const encoder=new VideoEncoder({output(chunk){
 let u=new Uint8Array(chunk.byteLength+4);new DataView(u.buffer).setUint32(0,chunk.byteLength);chunk.copyTo(u.subarray(4));parts.push(u)
},error(e){fetch('/error',{method:'POST',body:String(e)})}})
encoder.configure({codec:'vp8',width:1440,height:900,bitrate:3000000,framerate:10/3,hardwareAcceleration:'prefer-software'})
for(let i=0;i<600;i++){
 show(i)
 c.fillStyle='#091522';c.fillRect(0,0,1440,900)
 text('AICUXORA    /    PS-03      +      SUMO    /    MULTI-JUNCTION    /    SEED 0',42,43,16,'#64eddb',700)
 text('Can six junctions clear a route together?',42,99,42,'white',700)
 text((i+1)+' / 600 s',1230,95,24,'#64eddb',700)
 let line='',y=146
 for(const word of $('caption').textContent.split(' ')){
 if(c.measureText(line+word).width>1250){text(line,42,y,24);line='';y+=31}
 line+=word+' '
 }
 text(line,42,y,24)
 for(let k=0;k<2;k++){
 const p=panels.children[k],x=42+685*k
 c.fillStyle='#12273c';c.fillRect(x,206,660,568)
 text(p.querySelector('h2').textContent,x+20,247,26,'#63e7d2',700)
 text(p.querySelector('p').textContent,x+20,285,19)
 c.fillStyle='#091522';c.fillRect(x+20,305,620,325)
 c.drawImage(p.querySelector('canvas'),x+20,305,620,325)
 p.querySelector('pre').textContent.split('\n').forEach((s,j)=>text(s,x+20,652+21*j,17))
 }
 text('Red dots show ambulances. Gold dots show buses. Teal rings show priority or an advance request.',42,818,21)
 text('Wait and ambulance delay are cumulative means in seconds. The final comparisons cover a separate 20-case test.',42,855,18,'#a3b9cc')
 c.fillStyle='#5ff2d0';c.fillRect(0,892,(i+1)*2.4,8)
 const frame=new VideoFrame(v,{timestamp:i*300000,duration:300000})
 encoder.encode(frame,{keyFrame:i%20===0});frame.close()
 if(i%10===9)await encoder.flush()
}
await encoder.flush();encoder.close();await fetch('/video',{method:'POST',body:new Blob(parts)})
}
encode().catch(e=>fetch('/error',{method:'POST',body:String(e)}))
</script>
"""

def num(n):
    return n.to_bytes(max(1,(n.bit_length()+7)//8),"big")

def tag(id,p):
    if isinstance(p,int):
        p=num(p)
    size=len(p)
    n=next(i for i in range(1,9) if size<(1<<(7*i))-1)
    return bytes.fromhex(id)+((1<<(7*n))+size).to_bytes(n,"big")+p

def mux(buf):
    header=tag("1a45dfa3",tag("4286",1)+tag("42f7",1)+tag("42f2",4)+tag("42f3",8)+tag("4282",b"webm")+tag("4287",2)+tag("4285",2))
    info=tag("1549a966",tag("2ad7b1",1000000)+tag("4489",struct.pack(">d",180000))+tag("4d80",b"AICUXORA")+tag("5741",b"AICUXORA"))
    tracks=tag("1654ae6b",tag("ae",tag("d7",1)+tag("73c5",1)+tag("83",1)+tag("86",b"V_VP8")+tag("23e383",300000000)+tag("e0",tag("b0",1440)+tag("ba",900))))
    pos=0
    clusters=[]
    for i in range(600):
        if pos+4>len(buf):
            raise ValueError(f"Truncated frame header at frame {i}")
        size=int.from_bytes(buf[pos:pos+4],"big")
        if size<=0 or pos+4+size>len(buf):
            raise ValueError(f"Invalid frame size {size} at frame {i}")
        frame=buf[pos+4:pos+4+size]
        pos+=size+4
        if i%20==0:
            clusters.append(tag("e7",i*300))
        clusters[-1]+=tag("a3",struct.pack(">BhB",129,i%20*300,0 if frame[0]&1 else 128)+frame)
    if pos!=len(buf):
        raise ValueError(f"Trailing bytes after 600 frames: {len(buf)-pos}")
    return header+tag("18538067",info+tracks+b"".join(tag("1f43b675",cl) for cl in clusters))

def find_chrome() -> str:
    for candidate in ("google-chrome", "chromium", "chromium-browser", "chrome", "chrome.exe"):
        found = shutil.which(candidate)
        if found:
            return found
    for path in (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe",
    ):
        if path.exists():
            return str(path)
    raise FileNotFoundError("Chrome/Chromium executable not found.")

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!="/":
            self.send_error(404)
            return
        body=(self.server.page+extra).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type","text/html;charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        raw_len=self.headers.get("Content-Length")
        if raw_len is None:
            self.send_error(411,"Missing Content-Length")
            return
        try:
            length=int(raw_len)
        except ValueError:
            self.send_error(400,"Invalid Content-Length")
            return
        if length<0 or (self.path=="/video" and length==0):
            self.send_error(400,"Invalid Content-Length")
            return
        data=self.rfile.read(length)
        if len(data)!=length:
            self.send_error(400,"Incomplete request body")
            return
        if self.path=="/video":
            (out/"corridor.webm").write_bytes(mux(data))
            self.server.complete=True
        else:
            print(data[:500])
            self.server.failed=True
        self.send_response(200)
        self.end_headers()

if __name__=="__main__":
    page=(out/"walkthrough.html").read_text(encoding="utf8")
    chrome_bin=find_chrome()
    profile_dir=tempfile.mkdtemp(prefix="corridor-export")
    with http.server.HTTPServer(("127.0.0.1",0),Handler) as server:
        server.timeout=2
        server.page=page
        server.complete=server.failed=False
        popen_kwargs={"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}
        browser=subprocess.Popen(
            [chrome_bin,"--headless","--disable-gpu","--no-first-run","--user-data-dir="+profile_dir,f"http://127.0.0.1:{server.server_port}/"],
            **popen_kwargs,
        )
        end=time.monotonic()+100
        try:
            while not (server.complete or server.failed) and time.monotonic()<end:
                server.handle_request()
            assert server.complete
        finally:
            if browser.poll() is None:
                browser.terminate()
                try:
                    browser.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    browser.kill()
                    browser.wait(timeout=5)
            shutil.rmtree(profile_dir,ignore_errors=True)
