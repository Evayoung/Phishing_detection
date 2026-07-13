"""URL feature extraction for phishing detection.

Extracts 30 structural and lexical features from a URL, matching the exact order
and encoding defined in the UCI Phishing Websites Dataset (Mohammad et al., 2015).
Each feature returns -1 (phishing), 0 (suspicious), or 1 (legitimate) to align
with the training data encoding.
"""
from __future__ import annotations

import re
import socket
from urllib.parse import urlparse

import numpy as np


def _has_ip_in_hostname(hostname: str) -> bool:
    """Check if hostname is an IP address (IPv4)."""
    return bool(re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", hostname))


def extract_features(url: str) -> np.ndarray:
    """Extract 30 features from a URL for phishing classification.

    Returns a numpy array of 30 float values encoded as:
     1 = Legitimate (safe / normal)
    -1 = Phishing (suspicious / malicious)
     0 = Suspicious (neutral)

    matching the exact column order of the UCI dataset:
    
    0:  having_IP_Address
    1:  URL_Length
    2:  Shortining_Service
    3:  having_At_Symbol
    4:  double_slash_redirecting
    5:  Prefix_Suffix
    6:  having_Sub_Domain
    7:  SSLfinal_State
    8:  Domain_registeration_length
    9:  Favicon
    10: port
    11: HTTPS_token
    12: Request_URL
    13: URL_of_Anchor
    14: Links_in_tags
    15: SFH
    16: Submitting_to_email
    17: Abnormal_URL
    18: Redirect
    19: on_mouseover
    20: RightClick
    21: popUpWidnow
    22: Iframe
    23: age_of_domain
    24: DNSRecord
    25: web_traffic
    26: Page_Rank
    27: Google_Index
    28: Links_pointing_to_page
    29: Statistical_report
    """
    if not url:
        return np.zeros(30)

    try:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        hostname = parsed.hostname or ""
        path = parsed.path or ""
        query = parsed.query or ""
        scheme = parsed.scheme or ""
        url_lower = url.lower()
    except Exception:
        return np.zeros(30)

    features = np.zeros(30)

    # --- 0. having_IP_Address (IP in hostname -> Phishing) ---
    features[0] = -1 if _has_ip_in_hostname(hostname) else 1

    # --- 1. URL_Length (Short -> Legitimate, Long -> Phishing) ---
    length = len(url)
    if length < 54:
        features[1] = 1
    elif 54 <= length <= 75:
        features[1] = 0
    else:
        features[1] = -1

    # --- 2. Shortining_Service (Shortener used -> Phishing) ---
    shorteners = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "is.gd", "buff.ly", "ow.ly", "rebrand.ly"}
    features[2] = -1 if any(s in hostname for s in shorteners) else 1

    # --- 3. having_At_Symbol (@ in URL -> Phishing) ---
    features[3] = -1 if "@" in url else 1

    # --- 4. double_slash_redirecting (// in path -> Phishing) ---
    proto_len = len(scheme) + 3 if scheme else 7
    features[4] = -1 if url.find("//", proto_len) != -1 else 1

    # --- 5. Prefix_Suffix (- in hostname -> Phishing) ---
    features[5] = -1 if "-" in hostname else 1

    # --- 6. having_Sub_Domain (Subdomains count) ---
    parts = hostname.split(".")
    if "www" in parts:
        parts.remove("www")
    sub_count = len(parts) - 2 if len(parts) >= 2 else 0
    if sub_count == 0:
        features[6] = 1
    elif sub_count == 1:
        features[6] = 0
    else:
        features[6] = -1

    # --- 7. SSLfinal_State (HTTPS -> Legitimate, HTTP -> Phishing) ---
    features[7] = 1 if scheme == "https" else -1

    # --- 8. Domain_registeration_length (heuristic based on domain length) ---
    domain_parts = hostname.split(".")
    main_domain = domain_parts[-2] if len(domain_parts) >= 2 else domain_parts[0]
    features[8] = -1 if len(main_domain) <= 5 else 1

    # --- 9. Favicon (Default: legitimate) ---
    features[9] = 1

    # --- 10. port (Non-standard port -> Phishing) ---
    features[10] = -1 if parsed.port is not None and parsed.port not in (80, 443) else 1

    # --- 11. HTTPS_token (HTTPS token in hostname -> Phishing) ---
    features[11] = -1 if "https" in hostname else 1

    # --- 12. Request_URL (Default: legitimate) ---
    features[12] = 1

    # --- 13. URL_of_Anchor (heuristic based on suspicious path keywords) ---
    suspicious_path = any(kw in path for kw in ("login", "signin", "bank", "verify", "secure", "confirm"))
    features[13] = -1 if suspicious_path else 1

    # --- 14. Links_in_tags (Default: legitimate) ---
    features[14] = 1

    # --- 15. SFH (Default: legitimate) ---
    features[15] = 1

    # --- 16. Submitting_to_email (mailto: or email address -> Phishing) ---
    has_email = "mailto:" in url_lower or bool(re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", url))
    features[16] = -1 if has_email else 1

    # --- 17. Abnormal_URL (Scheme in path/query -> Phishing) ---
    features[17] = -1 if "http://" in path or "https://" in path or "http://" in query else 1

    # --- 18. Redirect (Redirects count > 1 -> Phishing) ---
    features[18] = -1 if url.count("//") > 1 else 0

    # --- 19. on_mouseover (Custom status bar handlers -> Phishing) ---
    has_mouseover = any(kw in url_lower for kw in ("onmouseover", "onfocus", "onblur"))
    features[19] = -1 if has_mouseover else 1

    # --- 20. RightClick (Right-click disabled -> Phishing) ---
    has_rc_block = any(kw in url_lower for kw in ("oncontextmenu", "no-right"))
    features[20] = -1 if has_rc_block else 1

    # --- 21. popUpWidnow (Default: legitimate) ---
    features[21] = 1

    # --- 22. Iframe (Default: legitimate) ---
    features[22] = 1

    # --- 23. age_of_domain (Default: legitimate) ---
    features[23] = 1

    # --- 24. DNSRecord (DNS fails to resolve -> Phishing) ---
    try:
        socket.getaddrinfo(hostname, None)
        features[24] = 1
    except Exception:
        features[24] = -1

    # --- 25. web_traffic (Default: legitimate) ---
    features[25] = 1

    # --- 26. Page_Rank (Default: legitimate) ---
    features[26] = 1

    # --- 27. Google_Index (Default: legitimate) ---
    features[27] = 1

    # --- 28. Links_pointing_to_page (Default: legitimate) ---
    features[28] = 1

    # --- 29. Statistical_report (phishing words -> Phishing) ---
    phishing_words = {"free", "win", "prize", "lottery", "winner", "gift", "reward", "claim", "paypal", "ebay", "amazon"}
    has_phish_words = any(w in url_lower for w in phishing_words)
    features[29] = -1 if has_phish_words else 1

    return features


def extract_features_df(url: str, feature_names: list[str]):
    """Extract features and return as a DataFrame with proper feature names."""
    import pandas as pd

    return pd.DataFrame([extract_features(url)], columns=feature_names)


# Canonical feature names matching the UCI dataset columns exactly
FEATURE_NAMES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]