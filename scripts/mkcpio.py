import os, sys, stat
root=sys.argv[1]; out=sys.argv[2]
entries=[]
def add(path, name):
    st=os.lstat(path)
    mode=st.st_mode
    if stat.S_ISLNK(mode):
        data=os.readlink(path).encode()
        entries.append((name, mode, 0, 0, data, 0, 0))
    elif stat.S_ISDIR(mode):
        entries.append((name, mode, 0, 0, b'', 0, 0))
    elif stat.S_ISREG(mode):
        with open(path,'rb') as f: data=f.read()
        entries.append((name, mode, 0, 0, data, 0, 0))
for dirpath, dirs, files in os.walk(root):
    dirs.sort(); files.sort()
    rel=os.path.relpath(dirpath, root)
    if rel != '.':
        add(dirpath, rel)
    for f in files:
        p=os.path.join(dirpath,f)
        add(p, os.path.relpath(p, root))
# special devices
for name, major, minor in [('dev/console',5,1),('dev/null',1,3),('dev/zero',1,5),('dev/tty',5,0),('dev/random',1,8),('dev/urandom',1,9)]:
    entries.append((name, stat.S_IFCHR|0o666, 0, 0, b'', major, minor))
# remove duplicates from walk if any
seen=set(); uniq=[]
for e in entries:
    if e[0] in seen: continue
    seen.add(e[0]); uniq.append(e)
entries=uniq
outb=bytearray(); ino=1
def pad4(b):
    while len(b)%4: b.append(0)
for name, mode, uid, gid, data, rmaj, rmin in entries:
    if name=='.': continue
    nm=name.encode()+b'\0'
    hdr=("070701%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x" % (
        ino, mode, uid, gid, 1, 0, len(data), 0, 0, rmaj, rmin, len(nm), 0)).encode()
    ino+=1
    outb+=hdr+nm; pad4(outb); outb+=data; pad4(outb)
nm=b'TRAILER!!!\0'
hdr=("070701%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x" % (
    ino, 0,0,0,1,0,0,0,0,0,0,len(nm),0)).encode()
outb+=hdr+nm; pad4(outb)
open(out,'wb').write(outb)
