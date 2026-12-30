# Hermes voice proxy for Home Assistant

Lets Home Assistant's voice assistant talk to [Hermes Agent](https://hermes-agent.nousresearch.com/docs)
without long silences.

An agent that checks a calendar or searches the web can take 10 to 30 seconds. This proxy fills that gap:

- **Quick answers** (under 3 seconds) go straight through.
- **Slow answers** get a spoken acknowledgement first ("Hang on, I'm looking into that right now."),
  and the real answer follows in the same message.
- **Voice satellites** hear the acknowledgement, the turn ends, and the answer is announced on the same
  device when it is ready.

It is a single Python file with no dependencies.

## How it works

```
Home Assistant (Ollama integration) --> this proxy --> Hermes API server
                 ^                           |
                 +---- late announcements ---+
```

To Home Assistant the proxy looks like an Ollama server, because the built-in Ollama integration can
stream. Hermes itself controls your home through its own connection, for example Home Assistant's MCP
server.

Right after the acknowledgement the proxy sends the start of the next sentence ("Here's what I
found:"). Piper only speaks a sentence once the next one has begun, so without this the acknowledgement
would stay silent until the answer arrived.

Acknowledgements are picked from built-in English and Hungarian phrases. You can also configure a small,
fast LLM to write one that fits the question. It runs while Hermes is already working, so it adds no delay.

## Requirements

- Python 3.9 or newer
- Hermes Agent with its API server enabled and `API_SERVER_KEY` set
- Home Assistant with an Ollama integration that has an API key field (tested with 2026.11 and 2026.12)

## Install

On the machine that runs Hermes, as root:

```bash
install -D -m 755 hermes_voice_proxy.py /usr/local/lib/hermes-voice-proxy/hermes_voice_proxy.py
install -m 600 .env.example /etc/hermes-voice-proxy.env
install -m 644 deploy/hermes-voice-proxy.service /etc/systemd/system/
```

Fill in `/etc/hermes-voice-proxy.env`, then start it:

```bash
systemctl daemon-reload
systemctl enable --now hermes-voice-proxy
```

## Connect Home Assistant

1. Add the **Ollama** integration. URL: `http://<proxy address>:8645`, API key: your `API_SERVER_KEY`.
2. Add a conversation agent to it with the model `hermes-agent:latest`. Leave "Control Home Assistant"
   empty if Hermes already controls your home.
3. Choose that agent in a voice assistant under Settings > Voice assistants.

For voice satellites, add this line to the end of the agent's instructions. It tells the proxy which
device to answer on, and is removed before the text reaches Hermes:

```jinja
{% set d = llm_context.device_id if llm_context else none %}[satellite:{{ (device_entities(d) | select('match', 'assist_satellite\\.') | list | first | default('none')) if d else 'none' }}]
```

Late announcements need `HA_URL` and `HA_TOKEN`.

## Security

**Treat this port like a shell.** Depending on its toolsets, Hermes can run commands on its host, so
anyone who can send it a question may be able to do the same.

- Every request needs the API key, except the health, version and root pages. The proxy will not start
  without one.
- It listens on `127.0.0.1` by default. If Home Assistant is on another machine, set
  `LISTEN_HOST=0.0.0.0` and allow only that machine through the firewall. With nftables, where
  `192.0.2.10` stands for Home Assistant:

  ```
  table inet voice_proxy {
    chain input {
      type filter hook input priority filter - 10; policy accept;
      iif "lo" accept
      tcp dport 8645 ip saddr != 192.0.2.10 drop
      tcp dport 8645 meta nfproto ipv6 drop
    }
  }
  ```

- Traffic is plain HTTP, so keep it on a network you trust.
- Use a token from a non-admin Home Assistant user for `HA_TOKEN`.
- Questions and answers are not logged unless you set `LOG_TEXT=1`. If you configure an acknowledgement
  LLM, it receives the text of each question.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests start the real proxy against fake Hermes, Home Assistant and LLM servers. No accounts or
network access are needed.

## Limitations

- Announcing on a satellite is only tested against a fake Home Assistant, not on real hardware.
- Acknowledgements exist in English and Hungarian only.

## License

[MIT](LICENSE)
