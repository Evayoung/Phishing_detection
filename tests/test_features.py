"""Unit tests for URL feature extraction aligned with the UCI column ordering and encoding."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from feature_extraction import extract_features


class TestExtractFeatures:
    """Tests for the extract_features function."""

    def test_empty_url_returns_zeros(self):
        features = extract_features("")
        assert len(features) == 30
        assert all(f == 0 for f in features)

    def test_legitimate_url_returns_30_features(self):
        features = extract_features("https://www.google.com")
        assert len(features) == 30

    def test_legitimate_url_has_negative_ip_feature(self):
        features = extract_features("https://www.google.com")
        # Feature 0: having_IP_Address — should be 1 (legitimate, no IP) for google.com
        assert features[0] == 1

    def test_phishing_url_has_at_symbol(self):
        features = extract_features("http://user@phishing-site.com/login")
        # Feature 3: having_At_Symbol — should be -1 (phishing)
        assert features[3] == -1

    def test_ip_address_detected(self):
        features = extract_features("http://192.168.1.1/login")
        # Feature 0: having_IP_Address — should be -1 (phishing indicator)
        assert features[0] == -1

    def test_long_url_flagged(self):
        url = "https://" + "a" * 100
        features = extract_features(url)
        # Feature 1: URL_Length >= 75 — should be -1 (phishing)
        assert features[1] == -1

    def test_multiple_subdomains(self):
        features = extract_features("https://sub1.sub2.sub3.example.com")
        # Feature 6: having_Sub_Domain >= 3 — should be -1 (phishing)
        assert features[6] == -1

    def test_https_scheme(self):
        features = extract_features("https://www.example.com")
        # Feature 7: SSLfinal_State (https scheme proxy) — should be 1 (legitimate)
        assert features[7] == 1

    def test_http_scheme(self):
        features = extract_features("http://www.example.com")
        # Feature 7: SSLfinal_State (http scheme proxy) — should be -1 (insecure)
        assert features[7] == -1

    def test_suspicious_keywords(self):
        features = extract_features("http://phishing.com/login/verify/account")
        # Feature 13: URL_of_Anchor — should be -1 (phishing)
        assert features[13] == -1

    def test_phishing_words(self):
        features = extract_features("http://scam.com/free/prize/winner")
        # Feature 29: Statistical_report (phishing keywords) — should be -1 (phishing)
        assert features[29] == -1

    def test_port_in_url(self):
        features = extract_features("http://example.com:8080/page")
        # Feature 10: port — should be -1 (phishing)
        assert features[10] == -1

    def test_no_port_in_url(self):
        features = extract_features("http://example.com/page")
        # Feature 10: port — should be 1 (legitimate)
        assert features[10] == 1

    def test_email_in_url(self):
        features = extract_features("http://user@example.com")
        # Feature 16: Submitting_to_email — should be -1 (phishing)
        assert features[16] == -1

    def test_short_domain(self):
        features = extract_features("http://ab.xyz/login")
        # Feature 8: Domain_registeration_length (short domain proxy) — should be -1 (phishing)
        assert features[8] == -1

    def test_malformed_url_returns_30(self):
        features = extract_features("not a url at all")
        assert len(features) == 30

    def test_feature_values_are_valid(self):
        """All features should be -1, 0, or 1."""
        test_urls = [
            "https://www.google.com",
            "http://192.168.1.1/login",
            "http://phishing.tk/free/prize",
            "",
            "http://example.com:8080/page?q=1&r=2&s=3",
        ]
        for url in test_urls:
            features = extract_features(url)
            for i, f in enumerate(features):
                assert f in (-1.0, 0.0, 1.0), f"Feature {i} = {f} for URL '{url}'"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])