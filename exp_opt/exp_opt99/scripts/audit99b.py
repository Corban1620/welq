"""exp99 Step0: forensic ISA/resource audit of exp98 tree-v2/C1/C2 + exp97-vs-98 tree diff."""
import os,sys,json,re,subprocess,shutil,time
from pathlib import Path
WORK=Path('../exp_opt99/work'); RES=Path('../exp_opt99/results')
CU=Path('../exp_opt98/scripts/gemv98.cu').resolve()
PY='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt1/.venv/bin/python'
def envcmd():
    return f"source ../exp_opt1/configs/baseline.env"
def main():
    t00=time.time()
    lf=open(RES/'audit99.jsonl','a')
    # 1) tree code diff exp97 vs exp98 (why identical us?)
    def extract(path,fname):
        s=open(path).read()
        try: i=s.index(fname)
        except ValueError: return ''
        j=s.index('{',i); depth=0; k=j
        while True:
            if s[k]=='{': depth+=1
            elif s[k]=='}':
                depth-=1
                if depth==0: break
            k+=1
        return s[i:k+1]
    diffs={}
    for fn in ['void pair_unpack_dev','void quad_unpack_dev','void group_unpack_dev','void code_unrank_dev']:
        a=extract('../exp_opt97/scripts/gemv97.cu',fn); b=extract('../exp_opt98/scripts/gemv98.cu',fn)
        diffs[fn]=('IDENTICAL' if a==b else f'DIFFERS len97={len(a)} len98={len(b)}')
    lf.write(json.dumps(dict(kind='tree_diff_97_98',diffs=diffs))+chr(10)); lf.flush()
    print('diffs:',diffs,flush=True)
    # 2) compile with -Rpass-analysis=kernel-resource-usage
    incs=subprocess.run([PY,'-c',"from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths('cuda')))"],capture_output=True,text=True,env={**os.environ}).stdout.strip()
    if not incs:
        incs=subprocess.run([PY,'-c',"from torch.utils.cpp_extension import include_paths; print(' '.join('-isystem '+p for p in include_paths()))"],capture_output=True,text=True).stdout.strip()
    out_o=WORK/'audit98_gemv98.o'
    cmd=f"amdclang++ -isystem /usr/include/python3.14 -O3 --offload-arch=gfx1201 -Rpass-analysis=kernel-resource-usage -std=c++20 -fno-gpu-rdc -fPIC -DWITH_HIP -DWITH_HIP -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DHIPBLAS_V2 -DCUDA_HAS_FP16=1 -D__HIP_NO_HALF_OPERATORS__=1 -D__HIP_NO_HALF_CONVERSIONS__=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DTORCH_EXTENSION_NAME=gemv98ext -DTORCH_API_INCLUDE_EXTENSION_H -xc++ {CU} {incs} -c -o {out_o}"
    print('compiling audit object...',flush=True)
    r=subprocess.run(['bash','-lc',envcmd()+f" && {cmd}"],capture_output=True,text=True,timeout=900)
    (RES/'resource_usage99_raw.txt').write_text(r.stderr+r.stdout)
    print('compile rc',r.returncode,'stderr lines',len((r.stderr+r.stdout).splitlines()),flush=True)
    # parse resource blocks
    txt=r.stderr+r.stdout
    res={}
    # -Rpass format: "Function Name: ...\n  VGPRs: ... " style; also try "used N registers" fallback lines
    for m in re.finditer(r'Function Name:\s*(\S+)(.*?)(?=Function Name:|$)',txt,re.S):
        name=m.group(1); body=m.group(2)
        d={}
        for key in ['VGPRs','SGPRs','LDS Size','Spilled VGPRs','Spilled SGPRs','Occupancy','private_segment_fixed_size']:
            mm=re.search(rf'{key}[^\d]*(\d+)',body)
            if mm: d[key]=int(mm.group(1))
        if d: res[name]=d
    lf.write(json.dumps(dict(kind='resource_usage_98b',kernels=res,compile_rc=r.returncode))+chr(10)); lf.flush()
    print(json.dumps(res,indent=1)[:3000],flush=True)
    # 3) build .so via torch load (same flags as drivers) then objdump
    builddir=str(WORK/'extbuild98audit')
    shutil.rmtree(builddir,ignore_errors=True)
    buildpy=f'''
import sys; sys.path[:0]=["../exp_opt98/scripts"]
from torch.utils.cpp_extension import load
from pathlib import Path
ext=load(name="gemv98ext",sources=[str(Path("{CU}").resolve())],extra_cuda_cflags=["-O3","--offload-arch=gfx1201"],build_directory="{builddir}",verbose=False)
print("built")
'''
    (WORK/'build98audit.py').write_text(buildpy)
    r2=subprocess.run(['bash','-lc',envcmd()+f" && {PY} {WORK}/build98audit.py"],capture_output=True,text=True,timeout=900)
    print(r2.stdout[-500:],r2.stderr[-500:],flush=True)
    so=f'{builddir}/gemv98.cuda.o'
    dump=subprocess.run(['llvm-objdump','-d','--no-show-raw-insn',so],capture_output=True,text=True)
    (RES/'isa98_dump.txt').write_text(dump.stdout)
    # split by symbols: lines like "0000000000001234 <_Z11gemv_kernel...>:"
    lines=dump.stdout.splitlines()
    syms=[]
    for i,l in enumerate(lines):
        m=re.match(r'^[0-9a-f]+ <(.+)>:',l)
        if m: syms.append((i,m.group(1)))
    def kern_label(nm):
        if '__device_stub__' in nm: return None
        if 'gemv_kernelILi1ELi0ELi0' in nm: return 'tree-v2 (mode1,path0,layout0)'
        if 'gemv_kernelILi2ELi1ELi0' in nm: return 'C1 (mode2,path1,layout0)'
        if 'gemv_kernelILi2ELi2ELi0' in nm: return 'C2 (mode2,path2,layout0)'
        if 'gemv_kernelILi0ELi0ELi0' in nm: return 'load-v2 (mode0)'
        return None
    for idx,(li,nm) in enumerate(syms):
        lab=kern_label(nm)
        if not lab: continue
        end=syms[idx+1][0] if idx+1<len(syms) else len(lines)
        body=lines[li:end]
        ins=[l for l in body if re.search(r'\s[a-z_][a-z0-9_.]+\s',l) and ':' in l]
        n_branch=sum(1 for l in body if 's_cbranch' in l or re.search(r'\bs_branch\b',l))
        n_mulhi=sum(1 for l in body if 'mul_hi' in l)
        n_div=sum(1 for l in body if re.search(r'v_div|__udiv|__umod',l))
        n_buf=sum(1 for l in body if 'buffer_load' in l or 'flat_load' in l)
        top={}
        for l in body:
            m=re.search(r':\s+(\S+)',l)
            if m: top[m.group(1)]=top.get(m.group(1),0)+1
        top5=dict(sorted(top.items(),key=lambda kv:-kv[1])[:5])
        lf.write(json.dumps(dict(kind='isa_counts_b',kernel=lab,symbol=nm,total_insn_est=len(ins),n_s_cbranch=n_branch,n_mulhi=n_mulhi,n_div_ops=n_div,n_buffer_loads=n_buf,top5=top5))+chr(10)); lf.flush()
        print(lab,'insn~',len(ins),'cbranch',n_branch,'mulhi',n_mulhi,'div',n_div,'bufload',n_buf,'top',top5,flush=True)
    # div libcall symbols in .so
    nm_=subprocess.run(['llvm-nm',so],capture_output=True,text=True).stdout
    divsyms=[l for l in nm_.splitlines() if '__udiv' in l or '__umod' in l]
    lf.write(json.dumps(dict(kind='isa_divlib_b',symbols=divsyms))+chr(10)); lf.flush()
    print('divlib:',divsyms,'AUDIT99 DONE %.0fs'%(time.time()-t00),flush=True)
    lf.close()
if __name__=='__main__': main()
