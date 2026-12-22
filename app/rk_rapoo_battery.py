"""Conservative HID battery handling for the RK and Rapoo receiver IDs.

RK's 20-byte 0x13 request and command IDs follow the supplied protocol
reference. The identity payload is kept opaque; no retail model is inferred,
and the battery command is disabled until a target signature is verified.
Rapoo 24AE:1870 is passive-only: the legacy device-specific seven-byte
BB B0 status layout is decoded only when all documented discriminator and
range fields match. Both device routes remain pending physical-device verification.
"""
from dataclasses import dataclass
import time

from hid_win import HidDevice, HidP_Input, HidP_Output

RK_ID = (0x258A, 0x0150)
RAPOO_ID = (0x24AE, 0x1870)
RK_NAME = 'RK 2.4G keyboard receiver (model not identified)'
RAPOO_NAME = '雷柏 Rapoo 2.4G 接收器（型号未确认）'
REPORT_ID = 0x13
REPORT_LENGTH = 20
# Identity responses are intentionally not approved until a target-device
# capture establishes a trustworthy signature. Empty means the battery command
# is disabled for this PID, not that any six-byte response is accepted.
RK_APPROVED_IDENTITIES = frozenset()


@dataclass(frozen=True)
class Profile:
    protocol: str
    name: str


def profile_for(iface):
    identity = (iface.vid, iface.pid)
    if identity == RK_ID:
        return Profile('rk_258a_0150', RK_NAME)
    if identity == RAPOO_ID:
        return Profile('rapoo_24ae_1870', RAPOO_NAME)
    return None


def matches(iface, protocol):
    """Require the exact receiver, vendor collection, and report dimensions."""
    if protocol == 'rk_258a_0150':
        return ((iface.vid, iface.pid) == RK_ID
                and (iface.usage_page, iface.usage, iface.input_len, iface.output_len)
                == (0xFF02, 2, REPORT_LENGTH, REPORT_LENGTH))
    if protocol == 'rapoo_24ae_1870':
        return ((iface.vid, iface.pid) == RAPOO_ID
                and (iface.usage_page, iface.usage, iface.input_len)
                == (0xFF00, 2, 7))
    return False


def decode_rapoo_status(raw):
    """Decode the documented seven-byte BB B0 push report.

    The legacy device reader validated every discriminator before treating
    byte 6 as percentage; malformed frames remain unknown. This decoder is
    still scoped to this exact receiver/interface and has not been reverified
    on the physical device during this fork's work.
    """
    report = bytes(raw or b'')
    if (len(report) == 7 and report[:2] == b'\xBB\xB0'
            and report[2] == 0x01 and report[5] in (0x01, 0x02)
            and 1 <= report[6] <= 100):
        return report[6], report[5] == 0x02
    return None


def _check_rk_transport(dev, iface):
    if not matches(iface, 'rk_258a_0150') or not dev.write_access:
        raise ValueError('RK 接口不符合已知的 2.4G 20 字节厂商通道')
    if any(REPORT_ID not in _rk_report_ids(dev, kind)
           for kind in (HidP_Input, HidP_Output)):
        raise ValueError('RK 接口未同时声明 Input/Output Report 0x13，已停止查询')


def _rk_report_ids(dev, kind):
    """Collect declared Report IDs without borrowing another device's codec."""
    import ctypes
    import hid_win as hw
    ids = {int(cap.ReportID) for cap in dev.value_caps(kind)}
    is_input = kind == HidP_Input
    count = int(getattr(dev.caps, 'NumberInputButtonCaps' if is_input else 'NumberOutputButtonCaps'))
    if count:
        caps = (hw.HIDP_BUTTON_CAPS * count)()
        n = ctypes.c_ushort(count)
        status = hw.hid.HidP_GetButtonCaps(kind, ctypes.byref(caps), ctypes.byref(n), dev._preparsed)
        if status != hw.HIDP_STATUS_SUCCESS or n.value > count:
            raise ValueError('无法核对 RK 报告 ID')
        ids.update(int(cap.ReportID) for cap in caps[:n.value])
    return ids


def rk_frame(command):
    """Build the documented 20-byte RK receiver request with additive checksum."""
    if not 0 <= command <= 0xFF:
        raise ValueError('RK 命令超出单字节范围')
    packet = bytearray(REPORT_LENGTH)
    packet[0:3] = bytes((REPORT_ID, command, 1))
    packet[19] = sum(packet[:19]) & 0xFF
    return bytes(packet)


def decode_rk_reply(raw, command, payload_length):
    """Validate the documented RK reply header, payload length and checksum."""
    report = bytes(raw or b'')
    if len(report) != REPORT_LENGTH or report[0] != REPORT_ID or report[1] != command:
        return None
    if (report[2] != 1 or report[3] != 0
            or (report[4] & 0x0F) != payload_length):
        return None
    if sum(report[:19]) & 0xFF != report[19]:
        return None
    return report[5:5 + payload_length]


def rk_query(dev, command, payload_length, timeout=0.8):
    dev.drain()
    dev.write_output(rk_frame(command), use_hidd=False)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        report = dev.read_input(timeout_ms=100, length=REPORT_LENGTH)
        payload = decode_rk_reply(report, command, payload_length)
        if payload is not None:
            return payload
    raise TimeoutError(f'RK 命令 0x{command:02X} 未返回有效应答')


def _rk_identity(dev):
    identity = rk_query(dev, 0x05, 6)
    if identity not in RK_APPROVED_IDENTITIES:
        raise ValueError('RK 身份 payload 未在实机证据白名单中；未发送电量请求')
    return identity


def _rk_battery_percent(payload):
    payload = bytes(payload or b'')
    if len(payload) != 2 or payload[0] > 100:
        raise ValueError('RK 电量响应长度或百分比字段无效')
    # The second byte is documented only as flags. Do not infer charge state.
    return payload[0]


def _read_rk(dev, iface):
    _check_rk_transport(dev, iface)
    identity = _rk_identity(dev)
    payload = rk_query(dev, 0x4A, 2)
    level = _rk_battery_percent(payload)
    if _rk_identity(dev) != identity:
        raise ValueError('RK 配对身份在查询期间变化，已丢弃电量结果')
    return level, payload, identity


def _read_rapoo(dev, iface, timeout=3.0):
    if not matches(iface, 'rapoo_24ae_1870'):
        raise ValueError('雷柏接口不符合已知的 7 字节输入通道')
    reports = 0
    last = b''
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        report = dev.read_input(timeout_ms=200, length=iface.input_len)
        if not report:
            continue
        reports += 1
        last = bytes(report)
        decoded = decode_rapoo_status(last)
        if decoded is not None:
            level, charging = decoded
            detail = ('收到 BB B0 状态帧；充电状态已按已知字段解析'
                      if charging else '收到 BB B0 状态帧；按已知字段解析为未充电')
            return level, last, detail, charging
    if reports:
        return None, last, f'收到 {reports} 个输入报告，但未匹配已知 BB B0 状态帧；未解析电量', None
    return None, b'', '监听期间未收到输入报告；设备可能休眠或当前未上报电量', None


def read(iface, result_type):
    profile = profile_for(iface)
    if profile is None:
        return None
    extra = {'model_name': profile.name, 'connection': '2.4G', 'hardware_verified': False}
    if not matches(iface, profile.protocol):
        return result_type(ok=False, source=profile.protocol,
                           detail='接口 Usage 或报告长度与已知通道不符；未发送设备命令', extra=extra)
    try:
        if profile.protocol == 'rk_258a_0150':
            with HidDevice(iface.path, write=True) as dev:
                level, raw, identity = _read_rk(dev, iface)
            extra['identity_payload'] = identity.hex()
            return result_type(ok=True, level=level, raw_level=level, status='unknown',
                               raw=raw, source='RK 2.4G 0x13 电量查询（待实机验证）',
                               detail='身份响应已核验；充电标志含义未确认', extra=extra)
        with HidDevice(iface.path, write=False) as dev:
            level, raw, detail, charging = _read_rapoo(dev, iface)
        if level is not None:
            return result_type(ok=True, level=level, raw_level=level,
                               status='charging' if charging else 'discharging',
                               source='Rapoo BB B0 被动状态监听（待实机验证）',
                               detail=detail, raw=raw, extra=extra)
        return result_type(ok=False, source='Rapoo BB B0 被动状态监听（待实机验证）',
                           detail=detail, raw=raw, extra=extra)
    except (OSError, ValueError, TimeoutError) as exc:
        return result_type(ok=False, source=f'{profile.protocol}（待实机验证）',
                           detail=f'查询失败：{exc}', extra=extra)
