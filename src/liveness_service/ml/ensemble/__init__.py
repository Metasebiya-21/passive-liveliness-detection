"""MiniFASNet + MN3: the face is real only if every member says real (its p_real > 0.5). MiniFASNet catches flat
replays, MN3 masks; this rule did best on AxonLabs (LIVENESS_REPORT.md section 3). Needs the `minifasnet` extra and
MN3's weights in resources/lightweight/. Members always load from their own MODEL_DIR."""

import importlib

import numpy as np

MEMBERS = ("minifasnet", "lightweight")
MODEL_DIR = None
REAL_LABEL = 1  # predict() returns [p_spoof, p_real]


class AllMustAgree:
    """One 'model' wrapping every member: its p_real is the lowest member p_real, so it is real only if all are."""

    def __init__(self, device_id=0):
        self.members = []  # (name, real_label, models)
        for name in MEMBERS:
            impl = importlib.import_module(f"liveness_service.ml.{name}")
            models = impl.load(impl.MODEL_DIR, device_id)
            if not models:
                raise FileNotFoundError(f"no {name} model files in {impl.MODEL_DIR}")
            self.members.append((name, impl.REAL_LABEL, models))

    def crop(self, image, bbox):
        return image, bbox  # each member crops the face its own way in predict()

    def member_p_real(self, image, bbox):
        """{member name: p_real}, each member's models averaged as LivenessChecker does for one backend."""
        return {
            name: float(np.mean([m.predict(m.crop(image, bbox)) for m in models], axis=0)[real])
            for name, real, models in self.members
        }

    def predict(self, patch):
        p_real = min(self.member_p_real(*patch).values())
        return np.array([1 - p_real, p_real])


def load(model_dir=None, device_id=0):
    return [AllMustAgree(device_id)]
