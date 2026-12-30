"""Minimal HDF5 weight reader via the system libhdf5 (used because h5py was not available).
If h5py is installed it is used instead."""
import ctypes as C
import ctypes.util
import numpy as np


def load_h5(path):
    try:
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            f.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
        return out
    except ImportError:
        pass
    lib = C.CDLL(ctypes.util.find_library("hdf5_serial") or "libhdf5_serial.so.103")
    hid, hsize = C.c_int64, C.c_uint64
    def fn(name, res, *args):
        f = getattr(lib, name); f.restype = res; f.argtypes = list(args); return f
    fn("H5open", C.c_int)()
    fopen = fn("H5Fopen", hid, C.c_char_p, C.c_uint, hid)
    gopen = fn("H5Gopen2", hid, hid, C.c_char_p, hid)
    gnum = fn("H5Gget_num_objs", C.c_int, hid, C.POINTER(hsize))
    gname = fn("H5Gget_objname_by_idx", C.c_ssize_t, hid, hsize, C.c_char_p, C.c_size_t)
    gtype = fn("H5Gget_objtype_by_idx", C.c_int, hid, hsize)
    dopen = fn("H5Dopen2", hid, hid, C.c_char_p, hid)
    dspace = fn("H5Dget_space", hid, hid)
    ndims = fn("H5Sget_simple_extent_ndims", C.c_int, hid)
    dims = fn("H5Sget_simple_extent_dims", C.c_int, hid, C.POINTER(hsize), C.POINTER(hsize))
    dread = fn("H5Dread", C.c_int, hid, hid, hid, hid, hid, C.c_void_p)
    float_t = hid.in_dll(lib, "H5T_NATIVE_FLOAT_g")
    fid = fopen(str(path).encode(), 0, 0)
    if fid < 0:
        raise IOError(f"cannot open {path}")
    out = {}
    def walk(gid, prefix):
        n = hsize()
        gnum(gid, C.byref(n))
        for i in range(n.value):
            buf = C.create_string_buffer(512)
            gname(gid, i, buf, 512)
            name = buf.value
            kind = gtype(gid, i)            # 0 = group, 1 = dataset
            full = prefix + name.decode()
            if kind == 0:
                walk(gopen(gid, name, 0), full + "/")
            elif kind == 1:
                d = dopen(gid, name, 0)
                s = dspace(d)
                shape = (hsize * ndims(s))()
                dims(s, shape, None)
                arr = np.empty(tuple(shape), dtype=np.float32)
                dread(d, float_t, 0, 0, 0, arr.ctypes.data_as(C.c_void_p))
                out[full] = arr
    walk(gopen(fid, b"/", 0), "")
    return out
