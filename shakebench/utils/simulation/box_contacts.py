"""Guard the MuJoCo 3.9.0 box collider's eight-contact output contract."""

import ctypes as ct
import sys
from pathlib import Path
from threading import Lock

import mujoco

_BOX_LIMIT = 8
_MAX_CONTACTS = 50  # mjMAXCONPAIR in the MuJoCo 3.9.0 headers.
_install_lock = Lock()
_guard = None


class _PreContact(ct.Structure):
    # mjPreContact from the double-precision MuJoCo 3.9.0 Python distribution.
    _fields_ = [
        ("dist", ct.c_double),
        ("pos", ct.c_double * 3),
        ("normal", ct.c_double * 3),
        ("tangent", ct.c_double * 3),
    ]


_Collider = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(_PreContact), ct.c_int, ct.c_int, ct.c_double)


def install_box_contact_guard():
    """Reserve scratch space before the 3.9.0 collider writes any candidate points."""
    global _guard
    if mujoco.__version__ != "3.9.0":
        return
    with _install_lock:
        if _guard is not None:
            return
        # The bindings' shared object resolves symbols from the linked MuJoCo library.
        library = mujoco._functions.__file__
        if sys.platform == "win32":
            library = str(Path(mujoco.__file__).with_name("mujoco.dll"))
        geom_types = int(mujoco.mjtGeom.mjNGEOMTYPES)
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        table = (ct.c_void_p * (geom_types * geom_types)).in_dll(ct.CDLL(library), "mjCOLLISIONFUNC")
        index = box * geom_types + box
        collide = _Collider(table[index])

        @_Collider
        def guarded(model, data, output, first, second, margin):
            scratch = (_PreContact * _MAX_CONTACTS)()
            count = collide(model, data, scratch, first, second, margin)
            if count <= _BOX_LIMIT:
                ct.memmove(output, scratch, count * ct.sizeof(_PreContact))
                return count

            # The old collider emits edge intersections before corners. Keep the earlier
            # point in each closest pair so a redundant corner leaves the manifold first.
            keep = list(range(count))
            points = [tuple(contact.pos) for contact in scratch[:count]]
            while len(keep) > _BOX_LIMIT:
                _, redundant = min(
                    (sum((a - b) ** 2 for a, b in zip(points[i], points[j])), j) for i in keep for j in keep if i < j
                )
                keep.remove(redundant)
            for slot, index_to_copy in enumerate(keep):
                output[slot] = scratch[index_to_copy]
            return _BOX_LIMIT

        # The engine stores a process-wide function pointer, so keep this callback alive.
        _guard = guarded
        table[index] = ct.cast(_guard, ct.c_void_p).value
