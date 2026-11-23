# tests/test_sanitiser.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.helpers import sanitise_input

def test_zero_width_characters_removed():
    assert sanitise_input("http://pay\u200bpal.com/log\u00adin") == "http://paypal.com/login"

def test_newlines_preserved_for_emails():
    assert sanitise_input("Dear user,\nverify your account\n\nClick here") == "Dear user,\nverify your account\n\nClick here"

def test_fullwidth_characters_normalised():
    assert sanitise_input("\uff48\uff54\uff54\uff50://example.com") == "http://example.com"

def test_cyrillic_lookalike_is_kept_for_detection():
    assert "\u0430" in sanitise_input("http://\u0430pple.com")   # must stay visible to the homograph rule

def test_length_limit_and_non_string():
    assert len(sanitise_input("a" * 20000)) == 10000
    assert sanitise_input(None) == ""
