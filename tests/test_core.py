"""
tests/test_core.py — Unit tests for MRZ parsing and text utilities.
Run: pytest tests/ -v
"""
import pytest
from src.mrz import parse_mrz, verify_check_digit, _mrz_date
from src.utils import khmer_to_arabic, normalize_date


class TestCheckDigit:
    def test_valid(self):
        assert verify_check_digit("840912", 6) is True

    def test_invalid(self):
        assert verify_check_digit("840912", 9) is False

    def test_nid(self):
        assert verify_check_digit("101105287", 5) is True


class TestMRZDate:
    def test_1984(self):   assert _mrz_date("840912") == "12.09.1984"
    def test_1962(self):   assert _mrz_date("621203") == "03.12.1962"
    def test_pivot_30(self): assert _mrz_date("300101") == "01.01.2030"
    def test_pivot_31(self): assert _mrz_date("310101") == "01.01.1931"
    def test_empty(self):  assert _mrz_date("") is None


class TestParseMRZ:
    M1 = "IDKHM1011052875<<<<<<<<<<<<<<<<<"
    M2 = "8409126M2509127KHM<<<<<<<<<<<4"
    M3 = "TIT<<SAMOL<<<<<<<<<<<<<<<<<<<<<<"

    def test_nid(self):
        assert parse_mrz(self.M1, self.M2, self.M3)["nid"] == "101105287"

    def test_dob(self):
        assert parse_mrz(self.M1, self.M2, self.M3)["dob"] == "12.09.1984"

    def test_gender_male(self):
        assert parse_mrz(self.M1, self.M2, self.M3)["gender"] == "ប្រុស"

    def test_gender_female(self):
        m2 = "6212036F2708311KHM<<<<<<<<<<<4"
        result = parse_mrz("IDKHM4433225638<<<<<<<<<<<<<<<", m2, "RA<<CHARIYA<<<")
        assert result["gender"] == "ស្រី"

    def test_name(self):
        r = parse_mrz(self.M1, self.M2, self.M3)
        assert r["surname"] == "TIT"
        assert r["given_name"] == "SAMOL"

    def test_empty(self):
        assert parse_mrz("", "", "") == {}


class TestKhmerDigits:
    def test_pure(self):    assert khmer_to_arabic("១២៣") == "123"
    def test_mixed(self):   assert khmer_to_arabic("ខ្ពស់ ១៦៨") == "ខ្ពស់ 168"
    def test_arabic(self):  assert khmer_to_arabic("123") == "123"
    def test_empty(self):   assert khmer_to_arabic("") == ""


class TestNormalizeDate:
    def test_correct(self):   assert normalize_date("12.09.1984") == "12.09.1984"
    def test_slash(self):     assert normalize_date("12/09/1984") == "12.09.1984"
    def test_iso(self):       assert normalize_date("1984-09-12") == "12.09.1984"
    def test_khmer(self):     assert normalize_date("១២.០៩.១៩៨៤") == "12.09.1984"
    def test_digits(self):    assert normalize_date("12091984")    == "12.09.1984"
    def test_empty(self):     assert normalize_date("") is None
