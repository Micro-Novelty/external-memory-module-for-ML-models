## [-] Security Vulnerabilities report for AbstractIntegratedModule.

### Report vulnerabilities:
  - Contact Email: farrelp127@gmail.com
  - Private disclosure requires rigorous proof of the discovered vulnerabilities, reproduction and impact.
  - Provide your github account name as a credit that can be used as reporter or analyst.

### Note:
   - This section actively Documents regarding AbstractIntegratedModule Unpatched vulnerabilities (that is probably in progress of fixing) and Patched vulnerabilities in newer Versions of the library.

   ### [=] Note:
   - Unpatched vulnerabilities = shows lists of Unpatched ongoing Vulnerabilities in some Versions of AbstractIntegratedModule
   - Patched vulnerabilities = shows lists of Patched vulnerabilities

__________________________________________________________________________________________________________
### [UNPATCHED VULNERABILITIES]:
  - None.

_____________________________________________________________________________________________________________
###[PATCHED]:
### Vulnerabilities includes:

### Vulnerability 1 (CVE-2026-97386) — pickle.loads() before signature verification (line 6797)
   CONFIRMED. The exact sequence is:
   message = pickle.loads(data)          # line 6797 — deserializes first
   if not self._verify_signature(...):   # line 6802 — verifies AFTER
   This is a real pre-auth deserialization vulnerability.
   Any attacker who can reach the socket can send crafted pickle
   data that executes arbitrary code BEFORE the signature is ever checked.

### Vulnerability 2 (CVE-2026-97385) — allowed_ips empty = allow all (line 5714)
   CONFIRMED. The logic:
   if self.allowed_ips and ip not in self.allowed_ips:
       return False
   When allowed_ips is an empty set (default, line 5652),
   the condition short-circuits to False → return True → all IPs allowed.
   This is by design per the comment "Empty = allow all" but combined
   with claim 1, means ANY IP can trigger the unsafe deserialization.

### Vulnerability 3 (CVE-2026-97384) — binds to 0.0.0.0 (line 6010)
   CONFIRMED. No IP restriction at the bind level.

### Vulnerability 4 (CVE-2026-97383) — auth token logged in plaintext (line 5929)
   CONFIRMED:
   print(f'|| Authenticating agent: {agent_id} with token: {token}')
   logger.info(f"[==] Authenticating agent: {agent_id} with token: {token}")
   Both stdout AND log file contain the auth token in plaintext.
   Anyone with log access can extract valid tokens.

### Vulnerability 5: Authentication bypass in peer authentication
**CWE:** CWE-287. **Severity:** High.

**Summary**
`AgentDistributedInference._authenticate_agent` can accept a peer that does not know the shared token.

**Details** (from line 13040)
- A new `agent_id` with a wrong token falls through to the auto-add branch, is stored with BASIC trust, and the function returns `True`.
- If no token is configured, a `null` token equals `None` and is granted FULL trust (line 13048).
- An `agent_id` already in `highly_trusted_peer` is accepted without checking the token (line 13044).

**Reproduction**
Start the server with a token configured. Connect from an allowed address and send an authentication message with a different token. The connection is accepted.

**Impact**
An attacker who can reach the port and passes the IP check is treated as an authenticated peer. Combined with Vuln 2, the attacker obtains the shared token.


### Vulnerability 6: Shared token disclosed to peers
**CWE:** CWE-201. **Severity:** High.

**Summary**
The node sends its own authentication token to the other side of a connection.

**Details**
- `_send_agent_info` puts `self.auth_token` in its reply (line 13279).
- The client sends it before the server has proved its identity (line 13385).
- Prediction requests carry it again (lines 13718, 13750, 14528 and 27857).

**Reproduction**
Connect as a peer that passes authentication (see Vuln 1) and read the agent information reply. It contains the token.

**Impact**
A recipient can reuse the token to authenticate. In deployments where the token is also the signing key, it can sign messages as a trusted peer.


### Vulnerability 7: Messages accepted without signature or replay protection
**CWE:** CWE-347 and CWE-294. **Severity:** Medium to High.

**Summary**
Message signatures are verified only when the sender includes one.

**Details**
- `AgentDistributedInference._receive_message` checks the HMAC only if a `signature` field is present (line 13999).
- `ConsecutivePeerAgent._receive_message` does the same (line 26757).
- Neither checks a nonce or sequence number, so captured messages can be replayed.

**Reproduction**
Send a well-formed message with the `signature` field removed. It is processed as valid by the receiving function.

**Impact**
An attacker able to inject or alter traffic can forge or replay messages. In the main server, a separate crash in `_handle_client` stops inbound messages after authentication, which limits this path to outgoing connections there. The fallback agent is not affected by that crash.


### Vulnerability 8: Peer traffic not protected by TLS
**CWE:** CWE-319. **Severity:** Medium to High.

**Summary**
The main peer server does not apply TLS to accepted connections, even with SSL enabled.

**Details**
- `_accept_connections` (from line 13220) never wraps the accepted socket.
- Outgoing connections wrap the socket with the server-side context, so TLS connections between nodes fail.

**Reproduction**
Start the server with SSL enabled and connect with a plain TCP client. The server processes the plaintext data.

**Impact**
Tokens and data sent to this server can be read or altered by someone on the network path.


### Vulnerability 9: Denial of service from one malformed message
**CWE:** CWE-755. **Severity:** High.

**Summary**
An unauthenticated client can stop the peer server from accepting connections.

**Details**
The first message is read and processed on the accept thread. An unexpected type raises an exception, and the general handler executes `break` (line 13272).

**Reproduction**
Connect from an allowed address and send a correctly framed JSON array such as `[1]` as the first message. Later connections are no longer accepted.

**Impact**
Peer service is unavailable until restart. A slow client also delays other connections.

### Vulnerability 10: Weak authentication in the fallback peer agent
**CWE:** CWE-287 and CWE-319. **Severity:** Medium.

**Summary**
`ConsecutivePeerAgent` uses the raw shared secret as its login token.

**Details**
- The client sends `secret_key` as the token (line 26873).
- The client disables certificate verification in a fallback path (line 26852).
- The server compares with `!=` (line 27076). If `secret_key` is `None`, a message with no token passes.

**Reproduction**
Configure the agent with `secret_key=None` and send an authentication message without a token from an allowed address. The token check passes.

**Impact**
An allowed host can pass authentication without a secret, or a network observer can capture it. By default only `127.0.0.1` is allowed (line 26650), which limits exposure unless the list is extended.

## Vuln 11 report: Unsafe pickle loading of Transformer weights

**CWE:** CWE-502. **Severity:** High. The reporter proposed CVSS:3.1/AV:L/AC:L/PR:N/UI:R/S:U/C:H/I:H/A:H (7.8).

**Summary**

Loading a model memory from an untrusted SQLite `.db` file can run arbitrary code. `ModelStorage.load_transformer_weights` reads the stored weights with `allow_pickle=True` and does not verify a signature. No signing key or non-default setting is needed to exploit it.

**Details**

- Weights are read from the `weight_storage` table, either directly through SQLite or through the Rust `wc.load_transformer_weights` wrapper (line 11570).
- All three loading paths call `np.load(..., allow_pickle=True)` (lines 11573, 11592 and 11606).
- The bytes are not checked with the HMAC verification used for other model blobs.
- An `.npz` entry with object dtype is unpickled as soon as it is accessed, for example `data['W_q']`.
- A later validation error does not undo the code that has already run.
- The path is reached through `load_weights` (line 11686), which the pipeline calls when fitting or loading a model memory (lines 19459 and 19751).
- The repository’s `.py` file has carried these calls since the 1 November 2026 upload (commit `c853f81`). The reporter describes this as a regression of the fix for CVE-2026-97386.
- The reporter also lists `src/AbstractIntegratedModule.pyx` and `separated_module/model_storage.py` as affected.

**Reproduction**

Use a disposable environment and a harmless marker payload.

1. Create a model-memory database containing the `weight_storage` table.
2. Build an `.npz` archive whose `W_q` entry is an object array. Give the object a `__reduce__` method that only sets a marker variable.
3. Insert the archive as an active row with `model_type = 'transformer'`.
4. Call `load_transformer_weights` for that memory name.
5. Check the marker. On the affected code it is set, which shows that the payload ran.

This was reproduced on the reviewed `.py` file by calling the method directly, without the Rust module or a full pipeline run.

**Impact**

An attacker who gets a user to open or train against a crafted `.db` file can run code with the permissions of the Python process. That can expose data and credentials, alter models and files, or stop the service. Shared, downloaded or imported model memories are the likely delivery route.



### Users Impacted before:
- All users who have used the beta Version:
   - v0.1.0 -> v0.5.0
- All users who have used The official release:
   - v0.5.0 -> v0.8.1
- All users who used the Stable release:
  - v0.8.1 -> v1.4.6
  
## Patches:
### Fixed vulnerabilities in 0.8.2+:
- → Empty allowed_ips in PRODUCTION/HARDENED mode now DENIES external IPs instead of allowing all
- → Startup validation warns about dangerous config combinations
- → Loopback (127.0.0.1) always permitted for local agent comms
- → DEVELOPMENT/STAGING retains allow-all behavior with explicit warning
since local P2P testing requires it
- -> self-signed certificate now provides both server and client during P2P if users dont manually provide their CERT and key file or SSL contexts.
- -> used json.loads with utf-8 encoding for better security.

### Fixed vulnerabilities in >= v1.4.4 and v1.4.6:
- Any wrong token from a new peer was accepted and auto-trusted (the reported bug).
- {"token": null} got FULL trust when no token was configured.
- Cached peers skipped the token check.
- The shared secret was sent in AGENT_INFO, prediction requests and the fallback agent's login.
- Unsigned messages were accepted, and nothing blocked replays.
- One malformed first message stopped the server accepting connections, and a slow peer could stall it.
- The main server never applied TLS, despite logging that it was enabled.
- Peers could read other memories from your database or overwrite your node's peer_trust.
- The fallback agent accepted training data (X, y) from peers, and let a less confident peer override your local answer.
- Loaded with `allow_pickle=False` in all three paths of load_transformer_weights().
- saving `None` weights in save_transformer_weights() is removed, which NumPy stores as pickled object arrays.


### [CREDITS]:
[=] Vulnerabiliy Reporters:
- DU Hongfei
- nicholaswilliamsons09
- CVE-Hunter-Leo


