ARG BASE_IMAGE=realbench-qwen-agent:local
FROM ${BASE_IMAGE}
USER root
COPY acp_fixture.mjs release_gate.mjs install.mjs /opt/realbench-bridge/r05/
RUN node /opt/realbench-bridge/r05/install.mjs
LABEL org.realbench.qwen-agent.r05="1"
USER node
