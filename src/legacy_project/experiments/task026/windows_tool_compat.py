"""Execute unmodified bundled formatter on Windows (POSIX fchmod unavailable).
The missing descriptor-mode operation has no portable Windows equivalent;
skip that POSIX-only preservation operation on the newly created workbook.
"""
import os,sys,runpy
if os.name=='nt' and not hasattr(os,'fchmod'):os.fchmod=lambda fd,mode:None
target=sys.argv.pop(1);sys.argv[0]=target;sys.path.insert(0,os.path.dirname(target));runpy.run_path(target,run_name='__main__')
