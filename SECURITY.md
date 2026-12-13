# Security policy

## Report a vulnerability

Email **roli@hermes-labs.ai** with the affected version, impact, and enough
information to reproduce the issue. Remove secrets and private memory from any
attachments. Keep suspected vulnerabilities out of public issues until disclosure
is coordinated.

The HTTP and MCP services, CLI, client configuration writers, release workflows,
and published `fidelis-memory` package are in scope.

## Supported releases

Security fixes target the current stable release line. See the
[PyPI release history](https://pypi.org/project/fidelis-memory/#history) for the
latest stable release and any prereleases. Use prereleases to evaluate upcoming
changes.

## Trust boundaries

- Fidelis is a single-machine memory service. Local processes with access to the
  loopback HTTP service can read and write memory without credentials. Keep the
  HTTP service bound to a trusted loopback interface and avoid forwarding it to
  untrusted networks. The Docker Compose stack publishes Fidelis and Ollama
  services on host loopback. Treat other containers on its network as trusted.
- Chroma, SQLite, and the local write queue store records without
  application-level encryption. Protect those files and backups through host
  permissions and storage controls. Write screening recognizes common secret
  patterns. Keep credentials and other high-risk material out of memory.
- Default retrieval makes no generative model call. Embedding can send input to
  the configured Ollama endpoint, which is local by default. Optional
  extraction, filtering, and scaffold routes may send records or prompts to
  the configured model service. An agent host may also include retrieved text
  in its own provider requests.
- Retrieved notes and imported data are untrusted content. Agent hosts must
  enforce their own authorization before acting on them.
