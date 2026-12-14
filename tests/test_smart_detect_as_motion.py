"""smartDetectAsMotion: person/vehicle/package detections optionally drive a
camera's Motion state. Run: python3 -m pytest

The ``test_off_*`` tests pin today's behaviour (setting off / absent) and were
written and passed BEFORE the feature existed. The handlers swallow every
``Exception`` (debug log only), so "must not happen" doubles are ``_Fatal``,
a BaseException, which the handlers cannot swallow.
"""

import threading
import time
import types

import pytest

from conftest import FakeDevice, FakeDevices

CAM = "cam1"
CAM2 = "cam2"


class _Fatal(BaseException):
    pass


class FakeCamera:
    def __init__(self, dev_id, name):
        self.id = dev_id
        self.name = name
        self.states = {"eventFeedLive": True}
        self.pluginProps = {}
        self.deviceTypeId = "protectCamera"


class Rig:
    def __init__(self, p, fake, props=None):
        self.p = p
        self.controller_dev = FakeDevice(1, props=props or {})
        self.cam = FakeCamera(11, "Cam One")
        self.cam2 = FakeCamera(12, "Cam Two")
        fake.devices = FakeDevices()
        for d in (self.controller_dev, self.cam, self.cam2):
            fake.devices.add(d)
        self.fake = fake
        self.controller = {
            "device": self.controller_dev,
            "cameras": {CAM: 11, CAM2: 12},
            "package_cameras": {},
            "protect_events_ws": types.SimpleNamespace(connected=True),
            "protect_private_ws": None,
            "motion_lock": threading.Lock(),
            "motion_sources": {},
            "smart_motion_cams": set(),
        }
        p.controllers = {1: self.controller}
        self.writes = []    # (camera name, normalised states)
        self.triggers = []  # (trigger id, camera name)
        self.mirrored = []  # states handed to the package-camera mirror
        devs = {11: self.cam, 12: self.cam2}

        def apply(dev, states):
            if not states:
                return
            self.writes.append((dev.name, _norm(states)))
            for s in states:
                devs[dev.id].states[s["key"]] = s["value"]

        p._apply_device_states = apply
        p._fire_trigger = lambda event_id, dev: self.triggers.append((event_id, dev.name))
        p._mirror_to_package_camera = lambda cid, cam_id, states: self.mirrored.append(list(states))

    def set_setting(self, on):
        self.controller_dev.pluginProps["smartDetectAsMotion"] = on

    # official events websocket
    def official(self, evt_type, event_id, cam=CAM, end=None, types_=("person",)):
        item = {"type": evt_type, "id": event_id, "device": cam, "start": 1000,
                "end": end, "smartDetectTypes": list(types_)}
        self.p._on_protect_events_ws(1, {"type": "update" if end else "add", "item": item})

    def person(self, event_id, cam=CAM, end=None, types_=("person",)):
        self.official("smartDetectZone", event_id, cam, end, types_)

    def motion(self, event_id, cam=CAM, end=None):
        self.official("motion", event_id, cam, end)

    # private fast path
    def private(self, event_id, cam=CAM, end=None):
        self.controller["protect_private_ws"] = types.SimpleNamespace(connected=True)
        data = {"type": "motion", "id": event_id, "camera": cam, "start": 1000, "end": end}
        self.p._on_protect_private_ws(1, ({"modelKey": "event"}, data))

    def take(self):
        out = (list(self.writes), list(self.triggers))
        self.writes.clear()
        self.triggers.clear()
        return out

    def motion_trigger_count(self):
        return sum(1 for t in self.triggers if t[0] == "motionDetected")

    def motion_writes(self):
        """Every motionDetected value written so far, in order."""
        return [s["value"] for _, st in self.writes for s in st if s["key"] == "motionDetected"]


def _norm(states):
    out = []
    for s in states:
        s = dict(s)
        if s["key"] in ("lastMotion", "lastPersonDetection", "lastAudio", "lastDoorbellRing"):
            s["value"] = "<ts>"
        out.append(s)
    return out


@pytest.fixture
def rig(env, monkeypatch):
    p, fake = env
    import plugin
    monkeypatch.setattr(plugin, "_decode_protect_private_frame", lambda raw: raw)
    return Rig(p, fake)


def _w(name, *states):
    return (name, list(states))


MOTION_ON = [{"key": "motionDetected", "value": True},
             {"key": "onOffState", "value": True, "uiValue": "Detected"},
             {"key": "lastMotion", "value": "<ts>"}]
MOTION_OFF = [{"key": "motionDetected", "value": False},
              {"key": "onOffState", "value": False, "uiValue": "Clear"}]
PERSON_ON = [{"key": "personDetected", "value": True},
             {"key": "lastPersonDetection", "value": "<ts>"}]
PERSON_OFF = [{"key": "personDetected", "value": False}]


# ---------------------------------------------------------------- setting OFF
# Pin today's behaviour. Run on the unmodified code first.

@pytest.mark.parametrize("setting", [None, False])
def test_off_person_start_end_never_touches_motion(rig, setting):
    if setting is not None:
        rig.set_setting(setting)
    rig.person("e1")
    assert rig.take() == ([_w("Cam One", *PERSON_ON)], [("personDetected", "Cam One")])
    rig.person("e1", end=2000)
    assert rig.take() == ([_w("Cam One", *PERSON_OFF)], [])


def test_off_vehicle_package_pinned(rig):
    rig.person("e1", types_=("vehicle", "package"))
    rig.person("e1", end=2000, types_=("vehicle", "package"))
    assert rig.take() == (
        [_w("Cam One", {"key": "vehicleDetected", "value": True},
            {"key": "packageDetected", "value": True}),
         _w("Cam One", {"key": "vehicleDetected", "value": False},
            {"key": "packageDetected", "value": False})],
        [("vehicleDetected", "Cam One"), ("packageDetected", "Cam One")])


def test_off_plain_motion_official_pinned(rig):
    rig.motion("m1")
    rig.motion("m1")  # interim update: nothing
    rig.motion("m1", end=2000)
    assert rig.take() == ([_w("Cam One", *MOTION_ON), _w("Cam One", *MOTION_OFF)],
                          [("motionDetected", "Cam One")])


def test_off_plain_motion_overlapping_person_pinned(rig):
    """Today a plain-motion end switches motion off even while a person event
    is still active, and a second plain motion fires the trigger again."""
    rig.motion("m1")
    rig.person("e1")
    rig.motion("m1", end=2000)
    rig.motion("m2")
    assert rig.take() == (
        [_w("Cam One", *MOTION_ON), _w("Cam One", *PERSON_ON),
         _w("Cam One", *MOTION_OFF), _w("Cam One", *MOTION_ON)],
        [("motionDetected", "Cam One"), ("personDetected", "Cam One"),
         ("motionDetected", "Cam One")])


def test_off_fast_path_pinned(rig):
    rig.private("p1")
    rig.motion("m1")           # official handler steps aside while fast path is live
    rig.person("e1")
    rig.private("p1", end=2000)
    assert rig.take() == (
        [_w("Cam One", *MOTION_ON), _w("Cam One", *PERSON_ON), _w("Cam One", *MOTION_OFF)],
        [("motionDetected", "Cam One"), ("personDetected", "Cam One")])
    # the fast path mirrors from dev.states
    assert rig.mirrored[-1][0] == {"key": "motionDetected", "value": False}


def test_off_two_cameras_independent(rig):
    rig.person("e1", cam=CAM)
    rig.person("e2", cam=CAM2)
    w, t = rig.take()
    assert [x[0] for x in w] == ["Cam One", "Cam Two"]
    assert not any(k == "motionDetected" for k, _ in t)


def test_off_does_not_consult_setting_when_absent_or_false_for_motion_events(rig):
    """Setting off: no motion writes from a smart event even if the controller
    device is unreadable (the lookup, if any, fails closed)."""
    rig.fake.devices = _ControllerLookupRaises(rig)
    rig.person("e1")
    rig.person("e1", end=2000)
    w, t = rig.take()
    assert all(s["key"] not in ("motionDetected", "onOffState", "lastMotion")
               for _, st in w for s in st)
    assert t == [("personDetected", "Cam One")]


# ----------------------------------------------------------------- setting ON

def test_on_person_start_turns_motion_on_once_and_end_turns_off(rig):
    rig.set_setting(True)
    rig.person("e1")
    w, t = rig.take()
    assert w == [_w("Cam One", *(PERSON_ON + MOTION_ON))]
    assert t == [("personDetected", "Cam One"), ("motionDetected", "Cam One")]
    rig.person("e1")  # interim update: nothing
    assert rig.take() == ([], [])
    rig.person("e1", end=2000)
    assert rig.take() == ([_w("Cam One", *(PERSON_OFF + MOTION_OFF))], [])


def test_on_motion_then_person_then_motion_end_keeps_motion_on(rig):
    rig.set_setting(True)
    rig.motion("m1")
    rig.take()
    rig.person("e1")
    w, t = rig.take()
    assert w == [_w("Cam One", *PERSON_ON)]          # no second motion write
    assert t == [("personDetected", "Cam One")]      # no second motion trigger
    rig.motion("m1", end=2000)
    w, t = rig.take()
    assert all(s["key"] != "motionDetected" for _, st in w for s in st)
    rig.person("e1", end=3000)
    w, _ = rig.take()
    assert w == [_w("Cam One", *(PERSON_OFF + MOTION_OFF))]


def test_on_person_then_plain_motion_fires_one_trigger(rig):
    rig.set_setting(True)
    rig.person("e1")
    rig.motion("m1")
    assert rig.motion_trigger_count() == 1
    rig.person("e1", end=2000)
    assert rig.motion_writes() == [True]  # still on: plain motion active
    rig.motion("m1", end=3000)
    assert rig.motion_writes() == [True, False]


def test_on_two_overlapping_smart_events(rig):
    rig.set_setting(True)
    rig.person("e1")
    rig.person("e2", types_=("vehicle",))
    assert rig.motion_trigger_count() == 1
    rig.person("e1", end=2000)
    assert rig.motion_writes() == [True]
    rig.person("e2", end=3000, types_=("vehicle",))
    assert rig.motion_writes() == [True, False]


def test_on_two_cameras_do_not_hold_each_other(rig):
    rig.set_setting(True)
    rig.person("e1", cam=CAM)
    rig.person("e2", cam=CAM2)
    assert rig.motion_trigger_count() == 2
    rig.person("e1", cam=CAM, end=2000)
    offs = [(n, s) for n, st in rig.writes for s in st
            if s["key"] == "motionDetected" and s["value"] is False]
    assert [n for n, _ in offs] == ["Cam One"]


def test_on_end_for_unknown_event_id_does_not_strand_motion(rig):
    rig.set_setting(True)
    rig.person("never-seen", end=2000)  # plugin started mid-event
    w, t = rig.take()
    assert w == [_w("Cam One", *(PERSON_OFF + MOTION_OFF))]
    assert t == []
    assert rig.controller["motion_sources"].get(CAM, set()) == set()


@pytest.mark.parametrize("types_", [(), ("animal",)])
def test_on_any_smart_type_counts_as_motion(rig, types_):
    rig.set_setting(True)
    rig.person("e1", types_=types_)
    w, t = rig.take()
    assert w == [_w("Cam One", *MOTION_ON)]          # no person/vehicle/package entries
    assert t == [("motionDetected", "Cam One")]
    rig.person("e1", end=2000, types_=types_)
    w, t = rig.take()
    assert w == [_w("Cam One", *MOTION_OFF)]
    assert t == []


def test_off_unlisted_smart_types_write_nothing(rig):
    rig.person("e1", types_=("animal",))
    rig.person("e1", end=2000, types_=("animal",))
    assert rig.take() == ([], [])


def test_unticked_mid_event_still_clears_motion(rig):
    rig.set_setting(True)
    rig.person("e1")
    assert rig.motion_writes() == [True]
    rig.set_setting(False)
    rig.person("e1", end=2000)
    assert rig.motion_writes() == [True, False]
    assert rig.controller["smart_motion_cams"] == set()


def test_unticked_after_plain_end_withheld_off_still_clears(rig):
    """Plain motion turned Motion on, a smart event overlapped, plain ended
    (off withheld), setting unticked, smart ends: Motion must still go off."""
    rig.set_setting(True)
    rig.motion("m1")
    rig.person("e1")
    rig.motion("m1", end=2000)
    rig.set_setting(False)
    rig.person("e1", end=3000)
    assert rig.motion_writes() == [True, False]


def test_ticked_only_at_end_writes_no_motion_on_and_strands_nothing(rig):
    """Setting off at start, on at end: no motion-on was ever written. The
    end writes an off (chosen: harmless, _apply_device_states drops it when
    Motion is already off, and it can never leave Motion stuck on)."""
    rig.person("e1")                       # off at start
    assert rig.motion_writes() == [] and rig.motion_trigger_count() == 0
    rig.set_setting(True)
    rig.person("e1", end=2000)
    assert rig.motion_trigger_count() == 0
    assert rig.motion_writes() == [False]
    assert rig.controller["motion_sources"].get(CAM, set()) == set()


def test_feed_drop_clears_owed_off_set(rig):
    rig.set_setting(True)
    rig.person("e1")
    assert rig.controller["smart_motion_cams"] == {CAM}
    rig.controller["event_feed_last_up"] = time.time() - 10_000
    rig.controller["protect_events_ws"] = types.SimpleNamespace(connected=False)
    rig.p._check_event_feed_health(1)
    assert rig.controller["smart_motion_cams"] == set()


def test_on_event_without_id_is_not_tracked_and_cannot_strand_motion(rig):
    rig.set_setting(True)
    rig.person("e1")
    rig.take()
    rig.person(None, end=2000)           # id-less end: nothing tracked for it
    # e1 is still active, so motion must stay on
    assert rig.motion_writes() == []
    rig.person("e1", end=3000)
    assert rig.motion_writes() == [False]
    assert rig.controller["motion_sources"].get(CAM, set()) == set()


def test_on_fast_path_overlapping_smart_event(rig):
    rig.set_setting(True)
    rig.private("p1")                    # fast path: plain motion on, one trigger
    rig.person("e1")                     # smart start while motion already on
    assert rig.motion_trigger_count() == 1
    rig.private("p1", end=2000)          # plain ends, smart still active
    assert rig.motion_writes() == [True]
    rig.person("e1", end=3000)
    assert rig.motion_writes() == [True, False]


def test_on_fast_path_private_end_last_turns_off(rig):
    rig.set_setting(True)
    rig.person("e1")
    rig.private("p1")
    rig.person("e1", end=2000)
    assert rig.motion_writes() == [True]
    rig.private("p1", end=3000)
    assert rig.motion_writes() == [True, False]
    assert rig.mirrored[-1][0] == {"key": "motionDetected", "value": False}


def test_on_motion_entries_reach_package_camera_mirror(rig):
    rig.set_setting(True)
    rig.person("e1")
    last = rig.mirrored[-1]
    by_key = {s["key"]: s["value"] for s in last}
    assert by_key["motionDetected"] is True
    assert by_key["onOffState"] is True
    assert by_key["lastMotion"] != ""


def test_feed_drop_clears_tracking_so_next_person_fires_again(rig):
    rig.set_setting(True)
    rig.person("e1")
    assert rig.motion_trigger_count() == 1
    rig.controller["event_feed_last_up"] = time.time() - 10_000
    rig.controller["protect_events_ws"] = types.SimpleNamespace(connected=False)
    rig.p._check_event_feed_health(1)
    assert rig.controller["motion_sources"].get(CAM, set()) == set()
    rig.controller["protect_events_ws"] = types.SimpleNamespace(connected=True)
    rig.person("e2")
    assert rig.motion_trigger_count() == 2


class _ControllerLookupRaises(FakeDevices):
    def __init__(self, rig):
        super().__init__()
        self.rig = rig
        for d in (rig.controller_dev, rig.cam, rig.cam2):
            self.add(d)

    def __getitem__(self, dev_id):
        if dev_id == self.rig.controller_dev.id:
            raise RuntimeError("lookup itself failed")
        return super().__getitem__(dev_id)


def test_on_setting_lookup_failure_is_treated_as_off(rig):
    rig.set_setting(True)                      # would be ON, but cannot be read
    rig.fake.devices = _ControllerLookupRaises(rig)
    rig.person("e1")                           # must not raise out of the handler
    rig.person("e1", end=2000)
    w, t = rig.take()
    assert all(s["key"] not in ("motionDetected", "onOffState", "lastMotion")
               for _, st in w for s in st)
    assert t == [("personDetected", "Cam One")]


def test_on_setting_read_fresh_each_event(rig):
    rig.person("e1")                           # off
    rig.person("e1", end=1500)
    assert rig.motion_trigger_count() == 0
    rig.set_setting(True)
    rig.person("e2")                           # on now, no restart needed
    assert rig.motion_trigger_count() == 1


def test_motion_state_never_written_when_feed_is_off_even_if_sources_linger(rig):
    """Tracking is kept regardless of the setting, but with it off nothing in
    it may ever reach the device."""
    rig.person("e1")
    rig.person("e1", end=2000)
    assert rig.controller["motion_sources"].get(CAM, set()) == set()
    assert rig.motion_writes() == []


# ------------------------------------------------------- restart-prop check

def _dev(props):
    return FakeDevice(1, props=props, type_id="unifiController")


def test_smart_detect_as_motion_change_does_not_restart_controller(env):
    p, _ = env
    a = _dev({"address": "h", "smartDetectAsMotion": False})
    b = _dev({"address": "h", "smartDetectAsMotion": True})
    assert p.didDeviceCommPropertyChange(a, b) is False
    c = _dev({"address": "other", "smartDetectAsMotion": True})
    assert p.didDeviceCommPropertyChange(a, c) is True
