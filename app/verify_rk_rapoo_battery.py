"""Offline gates and conservative protocol handling for RK/Rapoo receivers."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import battery
import peripheral_protocols as protocols
import rk_rapoo_battery as adapter


def iface(vid, pid, page, usage, input_len, output_len, *, feature_len=0):
    return SimpleNamespace(vid=vid, pid=pid, usage_page=page, usage=usage,
                           input_len=input_len, output_len=output_len,
                           feature_len=feature_len, path='fixture', product='',
                           manufacturer='')


def changed(device, **updates):
    fields = vars(device).copy()
    fields.update(updates)
    return SimpleNamespace(**fields)


RK = iface(*adapter.RK_ID, 0xFF02, 2, 20, 20)
RAPOO = iface(*adapter.RAPOO_ID, 0xFF00, 2, 7, 0)


class RkRapooBatteryTests(TestCase):
    def test_exact_profiles_and_interface_gates(self):
        self.assertEqual(protocols.profile_for(RK).protocol, 'rk_258a_0150')
        self.assertEqual(protocols.profile_for(RAPOO).protocol, 'rapoo_24ae_1870')
        self.assertIn('RK-S98RGB-New', adapter.RK_NAME)
        self.assertIn('MT760', adapter.RAPOO_NAME)
        self.assertTrue(protocols.matches_interface(RK))
        self.assertTrue(protocols.matches_interface(RAPOO))
        rejected = (
            changed(RK, pid=0x0151), changed(RK, usage=1),
            changed(RK, usage_page=0xFF01), changed(RK, input_len=19),
            changed(RK, output_len=21), changed(RAPOO, pid=0x1871),
            changed(RAPOO, usage=1), changed(RAPOO, usage_page=0xFF01),
            changed(RAPOO, input_len=8),
        )
        for candidate in rejected:
            with self.subTest(candidate=candidate):
                self.assertFalse(protocols.matches_interface(candidate))

    def test_rk_request_and_reply_framing(self):
        request = adapter.rk_frame(0x05)
        self.assertEqual(len(request), 20)
        self.assertEqual(request[:5], bytes((0x13, 0x05, 1, 0, 0)))
        self.assertEqual(sum(request[:19]) & 0xFF, request[19])

        reply = bytearray(20)
        reply[:5] = bytes((0x13, 0x05, 1, 0, 6))
        reply[5:11] = b'ABCDEF'
        reply[19] = sum(reply[:19]) & 0xFF
        self.assertEqual(adapter.decode_rk_reply(reply, 0x05, 6), b'ABCDEF')
        for malformed in (reply[:-1], bytes([0x12]) + reply[1:],
                          bytes([0x13, 0x4A]) + reply[2:],
                          bytes(reply[:19]) + bytes((reply[19] ^ 1,))):
            with self.subTest(malformed=malformed):
                self.assertIsNone(adapter.decode_rk_reply(malformed, 0x05, 6))

    def test_exact_observed_s98_identity_reply_is_accepted_only_for_identity(self):
        reply = adapter.RK_S98_OBSERVED_IDENTITY_FRAME
        self.assertIsNone(adapter.decode_rk_reply(reply, 0x4A, 2))
        self.assertEqual(adapter.decode_rk_reply(reply, 0x05, 6),
                         adapter.RK_S98_IDENTITY_PAYLOAD)

        changed_reply = bytearray(reply)
        changed_reply[10] ^= 1
        self.assertIsNone(adapter.decode_rk_reply(changed_reply, 0x05, 6))

    def test_approved_s98_identity_sends_battery_command_with_checksum_gate(self):
        dev = Mock(write_access=True)
        identity = adapter.RK_S98_IDENTITY_PAYLOAD
        with patch.object(adapter, '_rk_report_ids', return_value={0x13}), \
             patch.object(adapter, 'rk_query',
                          side_effect=[identity, b'\x52\x00', identity]) as query:
            level, payload, confirmed = adapter._read_rk(dev, RK)
        self.assertEqual((level, payload, confirmed), (82, b'\x52\x00', identity))
        self.assertEqual([call.args[1] for call in query.call_args_list],
                         [0x05, 0x4A, 0x05])

        battery_reply = bytearray(20)
        battery_reply[:7] = bytes((0x13, 0x4A, 1, 0, 2, 82, 0))
        battery_reply[19] = (sum(battery_reply[:19]) & 0xFF) ^ 1
        self.assertIsNone(adapter.decode_rk_reply(battery_reply, 0x4A, 2))

    def test_unknown_rk_identity_never_sends_battery_command(self):
        dev = Mock(write_access=True)
        with patch.object(adapter, '_rk_report_ids', return_value={0x13}), \
             patch.object(adapter, 'rk_query', return_value=b'ABCDEF') as query:
            with self.assertRaisesRegex(ValueError, '未发送电量请求'):
                adapter._read_rk(dev, RK)
        self.assertEqual([call.args[1] for call in query.call_args_list], [0x05])
        self.assertEqual(adapter.RK_APPROVED_IDENTITIES,
                         frozenset((adapter.RK_S98_IDENTITY_PAYLOAD,)))

    def test_rk_requires_report_id_on_input_and_output(self):
        dev = Mock(write_access=True)
        with patch.object(adapter, '_rk_report_ids', side_effect=[{0x13}, {5}]), \
             self.assertRaisesRegex(ValueError, '未同时声明'):
            adapter._read_rk(dev, RK)

    def test_rk_rejects_bad_battery_payloads(self):
        for payload in (b'', b'\x65\0', b'\x50'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                adapter._rk_battery_percent(payload)
        self.assertEqual(adapter._rk_battery_percent(b'\x52\x00'), 82)

    def test_rapoo_decoder_requires_all_known_fields(self):
        self.assertEqual(adapter.decode_rapoo_status(bytes.fromhex('bbb00102030153')),
                         (0x53, False))
        self.assertEqual(adapter.decode_rapoo_status(bytes.fromhex('bbb00102030253')),
                         (0x53, True))
        for raw in (b'', bytes.fromhex('bbb001020301'),
                    bytes.fromhex('baa00102030153'),
                    bytes.fromhex('bbb00202030153'),
                    bytes.fromhex('bbb00102030353'),
                    bytes.fromhex('bbb00102030100'),
                    bytes.fromhex('bbb00102030165')):
            with self.subTest(raw=raw):
                self.assertIsNone(adapter.decode_rapoo_status(raw))

    def test_rapoo_is_passive_and_returns_only_valid_status(self):
        dev = Mock()
        dev.read_input.return_value = bytes.fromhex('bbb00102030253')
        with patch.object(adapter.time, 'monotonic', side_effect=[0, 0, 2]):
            level, raw, detail, charging = adapter._read_rapoo(dev, RAPOO, timeout=1)
        self.assertEqual(level, 0x53)
        self.assertEqual(raw, bytes.fromhex('bbb00102030253'))
        self.assertIn('充电', detail)
        self.assertTrue(charging)
        dev.write_output.assert_not_called()
        dev.set_feature_report.assert_not_called()
        dev.get_feature_report.assert_not_called()

    def test_rapoo_invalid_or_absent_reports_do_not_make_level(self):
        dev = Mock()
        dev.read_input.return_value = bytes.fromhex('bbb00202030253')
        with patch.object(adapter.time, 'monotonic', side_effect=[0, 0, 2]):
            level, _, detail, charging = adapter._read_rapoo(dev, RAPOO, timeout=1)
        self.assertIsNone(level)
        self.assertIsNone(charging)
        self.assertIn('未匹配', detail)

        dev = Mock()
        with patch.object(adapter.time, 'monotonic', side_effect=[0, 2]):
            level, raw, detail, charging = adapter._read_rapoo(dev, RAPOO, timeout=1)
        self.assertIsNone(level)
        self.assertIsNone(charging)
        self.assertEqual(raw, b'')
        self.assertIn('未收到', detail)

    def test_unsupported_shape_does_not_open_or_send(self):
        wrong = changed(RK, usage_page=0xFF03)
        with patch.object(adapter, 'HidDevice') as hid:
            result = adapter.read(wrong, battery.BatteryResult)
        self.assertFalse(result.ok)
        self.assertIn('未发送设备命令', result.detail)
        hid.assert_not_called()
