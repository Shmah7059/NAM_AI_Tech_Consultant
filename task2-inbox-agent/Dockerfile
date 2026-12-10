FROM node:22-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY task2-inbox-agent/package.json /app/package.json
COPY task2-inbox-agent/tsconfig.json /app/tsconfig.json
RUN npm install

COPY task2-inbox-agent/src /app/src
RUN npm run build

EXPOSE 8002

CMD ["node", "dist/src/index.js"]
