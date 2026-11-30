import atexit
import contextlib
import os
import threading
import weakref
from dataclasses import dataclass

from faro.core.qt import drain_posted_qt_events
from faro.microscope.base import AbstractMicroscope


@dataclass(frozen=True)
class ConfigGroupControl:
    """A config group shown as a preset dropdown in ``faro-napari``.

    For ``PyMMCoreMicroscope.NAPARI_CONTROLS``, e.g.
    ``ConfigGroupControl("Binning")``. ``label`` defaults to the group name.
    """

    group: str
    label: str | None = None


@dataclass(frozen=True)
class ContinuousFocusControl:
    """A continuous (hardware) autofocus on/off toggle in ``faro-napari``.

    For ``PyMMCoreMicroscope.NAPARI_CONTROLS``. It drives the core's autofocus
    device (Nikon PFS, Olympus ZDC, ...) with ``enableContinuousFocus`` and
    shows whether the focus is locked.
    """

    label: str = "Continuous focus"


@dataclass(frozen=True)
class DeviceControl:
    """Every property of one device in ``faro-napari``.

    For ``PyMMCoreMicroscope.NAPARI_CONTROLS``, e.g. ``DeviceControl("Camera")``.
    Read-only properties are left out unless ``include_read_only`` is True.
    """

    device: str
    include_read_only: bool = False


@dataclass(frozen=True)
class PropertyToggle:
    """A check box in ``faro-napari`` that switches one property on and off.

    For ``PyMMCoreMicroscope.NAPARI_CONTROLS``, e.g.
    ``PropertyToggle("TransmittedIllumination 2", "Brightness", 120, "Lamp on")``.
    Unticking it remembers the property's value (changed with a slider, for
    example) and sets ``off_value``. Ticking it sets the remembered value, or
    ``on_value`` if there is none yet. It is ticked while the property is not
    at ``off_value``, so it follows changes made elsewhere. The property name
    must match exactly (no prefix match, since the check box writes).
    """

    device: str
    property: str
    on_value: str | int | float
    label: str
    off_value: str | int | float = 0


class PyMMCoreMicroscope(AbstractMicroscope):
    """Intermediate base for all pymmcore-plus-based microscopes.

    Subclasses must set ``self.mmc`` to a ``CMMCorePlus`` instance.

    Implements the :class:`AbstractMicroscope` MDA interface by delegating
    to ``self.mmc`` (run_mda, frameReady signal, cancel, etc.).

    Power properties (mapping channel config -> light-source device/property)
    are declared explicitly per microscope via ``POWER_PROPERTIES``. A
    ``PowerChannel`` whose config is not mapped raises in
    :meth:`resolve_power` rather than silently dropping the requested power.

    On construction, an atexit hook is registered that cancels any running
    MDA and unloads every Micro-Manager device when the interpreter shuts
    down. Without this, device adapters can stay bound to the dying Python
    process and prevent the next process from acquiring the same
    configuration. Subclasses with extra teardown (background threads,
    serial ports, etc.) should override :meth:`_teardown_hardware` rather
    than re-register their own hooks.
    """

    # This scope's Micro-Manager folder. ``micromanager_dir()`` decides which
    # folder is used; this one comes last.
    MICROMANAGER_PATH = "C:\\Program Files\\Micro-Manager-2.0"
    POWER_PROPERTIES: dict[str, tuple[str, str]] = {}
    # What the "Setup Control" dock of ``faro-napari`` shows, top to
    # bottom. An entry is one of:
    #   "Camera"                          -- a section heading
    #   (device, property)                -- one property; the row reads
    #   (device, property, label)            "device::property" or the label
    #   ConfigGroupControl("Binning")     -- a preset dropdown for a config group
    #   ContinuousFocusControl("PFS")     -- autofocus on/off with locked state
    #   DeviceControl("Camera")           -- every property of one device
    #   PropertyToggle(device, property, on_value, label)
    #                                     -- a check box: unticked sets
    #                                        off_value (0), ticked the value
    #                                        at the last untick, else on_value
    # A property name matches exactly, else as the prefix of a property (for
    # names an adapter builds at runtime). Missing devices, properties, groups
    # or autofocus are skipped with a warning. A ``_pfs_lock`` attribute on the
    # scope, if set, is held for every autofocus access of the toggle. None
    # keeps napari-micromanager's widget, which shows every
    # Intensity/Power/Level property of the config.
    NAPARI_CONTROLS: list | None = None
    # Which toolbar buttons of the pertzlab pymmcore-widgets build
    # (``faro.napari_launcher.PERTZLAB_WIDGETS``) ``faro-napari`` adds for this
    # scope, by label, e.g. ``["Stage Map"]``. None adds all of them, ``[]``
    # none. Without the pertzlab build there are no such buttons either way.
    NAPARI_WIDGETS: list[str] | None = None
    # Defaults of the faro-napari MDA widget. Either one not None puts the
    # hardware autofocus settings ("Use Hardware Autofocus on" axes, the
    # per-position AF offset) and "Include Z" behind an "Expert settings"
    # check box. Unticked, they are hidden and held at these defaults; the
    # per-position AF offset stays off. NAPARI_AF_AXES are the axes ticked
    # for autofocus, from "p", "t", "g" (None counts as none):
    # ("p",) for a PFS that autofocuses at each position, () for continuous
    # focus kept on for the whole run (e.g. the Olympus ZDC).
    # NAPARI_INCLUDE_Z ticks "Include Z" (None counts as True).
    NAPARI_AF_AXES: tuple[str, ...] | None = None
    NAPARI_INCLUDE_Z: bool | None = None
    # Text of the "Include Z" check box of the MDA position list, e.g.
    # "Include Z (uncheck if AF is on)". None keeps the default text.
    NAPARI_INCLUDE_Z_TEXT: str | None = None

    def micromanager_dir(self, path: str | None = None) -> str:
        """The Micro-Manager folder to use, in this order:

        1. ``path``, given by hand (``--kwarg micromanager_path=...``);
        2. the ``MICROMANAGER_PATH`` environment variable. The launchers of the
           offline bundle set it to a Micro-Manager folder next to the bundle
           if it is not set already;
        3. the class's ``MICROMANAGER_PATH``.

        Create the core with this folder (``CMMCorePlus(folder)``): without a
        folder, pymmcore-plus prefers the environment variable over ``path``.
        """
        return path or os.environ.get("MICROMANAGER_PATH") or self.MICROMANAGER_PATH

    def __init__(self):
        super().__init__()
        self.mmc = None  # subclasses must set this
        self._current_group: str | None = None

        # Register cleanup via a weakref so the hook doesn't pin the
        # microscope instance. self.mmc is checked at fire time because
        # subclasses set it after super().__init__() returns.
        weak_self = weakref.ref(self)

        def _atexit_teardown() -> None:
            scope = weak_self()
            if scope is None:
                return
            scope._teardown_hardware()

        atexit.register(_atexit_teardown)
        self._atexit_teardown = _atexit_teardown

    def _teardown_hardware(self) -> None:
        """Release all hardware held by this microscope.

        Called from the atexit hook registered in :meth:`__init__`, and
        also reusable as an explicit teardown step from subclasses that
        expose a public ``shutdown`` API. Override in subclasses to add
        extra cleanup (stopping background threads, closing serial ports,
        etc.) — call ``super()._teardown_hardware()`` last so device
        unload happens after subclass-owned threads have stopped.

        Suppresses exceptions so a flaky device can't prevent the rest
        of the teardown (or, in the atexit path, the interpreter's
        finalization) from running.
        """
        if self.mmc is None:
            return
        with contextlib.suppress(Exception):
            self.mmc.mda.cancel()
        with contextlib.suppress(Exception):
            self.mmc.unloadAllDevices()

    # ------------------------------------------------------------------
    # MDA interface implementation
    # ------------------------------------------------------------------

    def run_mda(self, event_iter):
        """Run the MDA on a thread that drains its posted Qt events before exiting.

        Like ``CMMCorePlus.run_mda``, but the acquisition thread calls
        :func:`~faro.core.qt.drain_posted_qt_events` after the run. Under the
        psygnal backend, GUI slots run on this thread and can leave Qt events
        on it; on Windows these deadlock the process at thread exit (see the
        helper's docstring).
        """
        if self.mmc.mda.is_running():
            raise ValueError(
                "Cannot start an MDA while the previous MDA is still running."
            )

        def _run_and_drain() -> None:
            try:
                self.mmc.mda.run(event_iter)
            finally:
                drain_posted_qt_events()

        thread = threading.Thread(target=_run_and_drain)
        thread.start()
        return thread

    def connect_frame(self, callback):
        self._check_signal_backend()
        self.mmc.mda.events.frameReady.connect(callback)

    def disconnect_frame(self, callback):
        self.mmc.mda.events.frameReady.disconnect(callback)

    def cancel_mda(self):
        self.mmc.mda.cancel()

    def connect_sequence_canceled(self, callback):
        self.mmc.mda.events.sequenceCanceled.connect(callback)

    def disconnect_sequence_canceled(self, callback):
        self.mmc.mda.events.sequenceCanceled.disconnect(callback)

    def resolve_group(self, config_name: str) -> str:
        """Return the channel group for *config_name*, auto-detecting if needed."""
        if self._current_group is None:
            self._current_group = self.mmc.getChannelGroup()
        if self._current_group:
            return self._current_group
        # getChannelGroup() was empty — find a group containing this preset
        for group in self.mmc.getAvailableConfigGroups():
            if config_name in self.mmc.getAvailableConfigs(group):
                self._current_group = group
                return group
        return ""

    def resolve_power(self, channel):
        """Return (device, property, power) for a PowerChannel, or None.

        Returns None only when the channel carries no power (a plain Channel,
        or a PowerChannel with ``power`` unset). When ``power`` IS set but no
        device/property mapping can be resolved, this raises instead of
        silently returning None — a silent None means the requested power is
        never pushed to the hardware and the light source stays at whatever
        value it happened to hold, which is a near-invisible failure.
        """
        power = getattr(channel, "power", None)
        if power is None:
            return None
        mapping = self.get_power_properties().get(channel.config)
        if mapping is None:
            known = sorted(self.get_power_properties())
            raise ValueError(
                f"PowerChannel {channel.config!r} sets power={power}, but no "
                f"power-property mapping resolves for it. It was not "
                f"auto-detected from the config and is not listed in "
                f"{type(self).__name__}.POWER_PROPERTIES. The requested power "
                f"would be silently ignored. Add an explicit mapping, e.g.\n"
                f"    POWER_PROPERTIES = {{..., {channel.config!r}: "
                f"('<device>', '<Color>_Level')}}\n"
                f"Currently mapped channels: {known or '(none)'}."
            )
        device_name, property_name = mapping
        return (device_name, property_name, power)

    # ------------------------------------------------------------------
    # Power property management
    # ------------------------------------------------------------------

    def get_power_properties(self) -> dict[str, tuple[str, str]]:
        """Return the microscope's declared config -> (device, property) map.

        Mappings are declared explicitly on the subclass via
        ``POWER_PROPERTIES``. There is no auto-detection: the LED-selection
        wiring differs per config (color-named presets vs numeric TTL states),
        so inferring it silently caused requested powers to be dropped without
        warning.
        """
        return dict(self.POWER_PROPERTIES)

    # ------------------------------------------------------------------
    # Internal: signal-backend safety net
    # ------------------------------------------------------------------

    def _check_signal_backend(self) -> None:
        """Fail loud if pymmcore-plus is using the Qt MDA signal backend.

        faro's async pipeline runs frameReady on the engine thread; the Qt
        backend routes it through queued delivery to the main thread instead,
        and the controller's pipeline silently never sees the frames. faro
        sets ``PYMM_SIGNALS_BACKEND='psygnal'`` from ``faro/__init__.py`` so
        any MDARunner constructed after that point is psygnal-backed -- but
        if a CMMCorePlus.mda was already accessed before ``import faro``
        (typically because ``import napari_micromanager`` ran first and its
        transitive ``import pymmcore_widgets`` set the env to ``'qt'``), the
        runner is locked Qt-backed and faro's override is too late. Detect
        that here so the user gets a clear remediation rather than silent
        frame loss.

        Accessing ``self.mmc.mda`` lazily constructs the runner if it hasn't
        been already, so this also doubles as a forcing function: a runner
        built right here picks up the now-correct env.
        """
        if self.mmc is None:
            return
        sig_type = type(self.mmc.mda.events).__name__
        if sig_type == "QMDASignaler":
            raise RuntimeError(
                "pymmcore-plus is using the Qt MDA signal backend "
                f"({sig_type}), but faro's async controller pipeline requires "
                "the synchronous psygnal backend so frameReady runs on the "
                "engine thread regardless of the main thread's state. With "
                "Qt-backed signals frame callbacks are queued to the main "
                "thread and the pipeline never sees a frame.\n\n"
                "Cause: a pymmcore-plus MDA runner was constructed before "
                "PYMM_SIGNALS_BACKEND was set to 'psygnal'. faro/__init__.py "
                "sets this as early as it can, but napari-micromanager "
                "(via pymmcore_widgets) sets it to 'qt' first whenever it "
                "imports before any faro import.\n\n"
                "Fix: ensure `import faro` (or any `from faro...`) runs "
                "before `import napari_micromanager` (or `import "
                "pymmcore_widgets`). Or, as the very first line of your "
                "notebook/script (above every import):\n\n"
                "    import os; os.environ['PYMM_SIGNALS_BACKEND'] = 'psygnal'"
            )

    def validate_hardware(self, events) -> bool:
        # Materialize once so both the base and util checks can iterate.
        events = list(events)
        ok = super().validate_hardware(events)
        if self.mmc is None:
            return ok  # nothing else to validate against
        from faro.core.utils import validate_hardware

        ok_mmc = validate_hardware(
            events, self.mmc, power_properties=self.get_power_properties()
        )
        return ok and ok_mmc
