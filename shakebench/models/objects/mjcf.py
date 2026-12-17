"""Load fixed task MJCFs while preserving robosuite object metadata and names."""

from pathlib import Path

import numpy as np
from robosuite.models.base import MujocoXML
from robosuite.models.objects import MujocoXMLObject

from shakebench.models import xml_path_completion


def load_task_mjcf(asset):
    model = MujocoXML(xml_path_completion("objects/shakebench/" + asset))
    _load_asset_includes(model)
    return model


def _load_asset_includes(model):
    for include in tuple(model.root.findall("include")):
        source = MujocoXML(str(Path(model.folder) / include.get("file")))
        _load_asset_includes(source)
        model.asset[:0] = list(source.asset)
        model.root.remove(include)


class FixedMJCFObject(MujocoXMLObject):
    """A complete authored object, including its joints, sites and placement bounds."""

    def __init__(self, asset, *, name):
        super().__init__(
            xml_path_completion("objects/shakebench/" + asset),
            name=name,
            joints=None,
            obj_type="all",
            duplicate_collision_geoms=False,
        )

    def _get_object_subtree(self):
        _load_asset_includes(self)
        original = self.root.get("model") + "_"
        if original != self.naming_prefix:
            for element in self.root.iter():
                for key, value in tuple(element.attrib.items()):
                    if value.startswith(original):
                        element.set(key, self.naming_prefix + value[len(original) :])
        return self.worldbody.find("body")

    def exclude_from_prefixing(self, inp):
        return True

    def _bound(self, name):
        return np.fromstring(self.root.find(f"./custom/numeric[@name='{name}']").get("data"), sep=" ")

    @property
    def bottom_offset(self):
        return self._bound("bottom_offset")

    @property
    def top_offset(self):
        return self._bound("top_offset")

    @property
    def horizontal_radius(self):
        return float(self._bound("horizontal_radius")[0])

    def get_bounding_box_half_size(self):
        return self._bound("bounding_box_half_size")
