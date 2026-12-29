# Security and privacy

The server binds to 127.0.0.1. Any process on the machine with access to the port can submit requests, change settings or remove managed weights. Use a trusted single-user machine. Keep the port off the public internet. The OpenAI client key is a placeholder.

For a second trusted device, use an authenticated SSH connection to the host with local forwarding (`ssh -N -L 127.0.0.1:1234:127.0.0.1:1234 user@host`). Use the same localhost address in the client. Anyone with this tunnel has administrative access.

The installer contacts GitHub, PyPI and Hugging Face for the requested downloads. Pinned catalog files and native archives are checked against SHA-256 values. This verifies downloaded bytes, not publisher trust. Imported files, local executable overrides, the Fermion package and the optional speech build are trusted native inputs. Review their sources. Only inline PNG and JPEG images are accepted in chat.

Chat contents stay in the browser tab and in transient worker memory. Whisper uses temporary WAV and text files during a request. OS paging, browser extensions and native runtimes are outside this service's control. Report vulnerabilities through GitHub private vulnerability reporting when available. Never post secrets, private prompts, or personal file paths in issues.
