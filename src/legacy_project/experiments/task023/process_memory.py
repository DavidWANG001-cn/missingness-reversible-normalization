"""Windows native process memory counters; no new monitoring dependency."""
import ctypes
from ctypes import wintypes
class Counters(ctypes.Structure):
 _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]
class Status(ctypes.Structure):
 _fields_=[('dwLength',wintypes.DWORD),('dwMemoryLoad',wintypes.DWORD)]+[(n,ctypes.c_ulonglong) for n in ['ullTotalPhys','ullAvailPhys','ullTotalPageFile','ullAvailPageFile','ullTotalVirtual','ullAvailVirtual','ullAvailExtendedVirtual']]
def memory():
 q=Counters();q.cb=ctypes.sizeof(q);handle=ctypes.windll.kernel32.GetCurrentProcess;handle.restype=wintypes.HANDLE
 fun=ctypes.windll.psapi.GetProcessMemoryInfo;fun.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
 if not fun(handle(),ctypes.byref(q),q.cb):raise OSError('GetProcessMemoryInfo failed')
 return q.WorkingSetSize,q.PeakWorkingSetSize
def total_memory():
 q=Status();q.dwLength=ctypes.sizeof(q);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(q));return q.ullTotalPhys
