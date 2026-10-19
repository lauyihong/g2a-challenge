"""Graphics capability probe for the rented container (2026-10-14).

1. EGL device platform (headless OpenGL): enumerate EGL devices, initialize each, print the GL vendor/renderer.
2. NVIDIA Vulkan ICD called directly (bypassing the system loader): negotiate the loader interface, then ask
   vk_icdGetInstanceProcAddr for vkCreateInstance and vkEnumerateInstanceVersion.
Read-only; prints results only.
"""
import ctypes
import ctypes.util

# ---------- 1. EGL ----------
try:
    egl = ctypes.CDLL('libEGL.so.1')
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    query_devices = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))(
        egl.eglGetProcAddress(b'eglQueryDevicesEXT'))
    get_platform_display = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)(
        egl.eglGetProcAddress(b'eglGetPlatformDisplayEXT'))
    query_device_string = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(
        egl.eglGetProcAddress(b'eglQueryDeviceStringEXT'))
    devs = (ctypes.c_void_p * 8)()
    n = ctypes.c_int()
    query_devices(8, devs, ctypes.byref(n))
    print('EGL devices:', n.value)
    EGL_PLATFORM_DEVICE_EXT, EGL_EXTENSIONS, EGL_VENDOR = 0x313F, 0x3055, 0x3053
    egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    egl.eglQueryString.restype = ctypes.c_char_p
    egl.eglQueryString.argtypes = [ctypes.c_void_p, ctypes.c_int]
    egl.eglGetError.restype = ctypes.c_int
    for i in range(n.value):
        try:
            ext = query_device_string(devs[i], EGL_EXTENSIONS)
        except Exception:
            ext = None
        dpy = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devs[i], None)
        major, minor = ctypes.c_int(), ctypes.c_int()
        ok = egl.eglInitialize(dpy, ctypes.byref(major), ctypes.byref(minor))
        vendor = egl.eglQueryString(dpy, EGL_VENDOR) if ok else None
        print(f'  device {i}: init={bool(ok)} err=0x{egl.eglGetError():x} version={major.value}.{minor.value} vendor={vendor} ext={(ext or b"")[:80]}')
except Exception as e:
    print('EGL probe failed:', repr(e))

# ---------- 2. NVIDIA Vulkan ICD directly ----------
try:
    icd = ctypes.CDLL('libGLX_nvidia.so.0')
    neg = icd.vk_icdNegotiateLoaderICDInterfaceVersion
    neg.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    neg.restype = ctypes.c_int
    for want in (7, 6, 5):
        v = ctypes.c_uint32(want)
        r = neg(ctypes.byref(v))
        print(f'negotiate want={want} -> result={r} supported={v.value}')
    gipa = icd.vk_icdGetInstanceProcAddr
    gipa.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    gipa.restype = ctypes.c_void_p
    for name in (b'vkCreateInstance', b'vkEnumerateInstanceVersion', b'vkEnumerateInstanceExtensionProperties'):
        print(name.decode(), '->', hex(gipa(None, name) or 0))
except Exception as e:
    print('ICD probe failed:', repr(e))
