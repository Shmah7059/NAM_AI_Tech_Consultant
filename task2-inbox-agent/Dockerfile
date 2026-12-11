FROM node:22-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pricing.json /app/pricing.json
COPY prompts /app/prompts
COPY contracts /app/contracts

COPY task2-inbox-agent/package.json /app/task2-inbox-agent/package.json
COPY task2-inbox-agent/package-lock.json /app/task2-inbox-agent/package-lock.json
COPY task2-inbox-agent/tsconfig.json /app/task2-inbox-agent/tsconfig.json
COPY task2-inbox-agent/tsconfig.build.json /app/task2-inbox-agent/tsconfig.build.json
WORKDIR /app/task2-inbox-agent
RUN npm ci

COPY task2-inbox-agent/emails /app/task2-inbox-agent/emails
COPY task2-inbox-agent/src /app/task2-inbox-agent/src
RUN npm run build

EXPOSE 8002

CMD ["node", "dist/src/index.js"]
