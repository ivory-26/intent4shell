# Build context: repository root so prebuild can read ./contracts if present.
# Example: docker build -f frontend/Dockerfile -t intentfit-frontend .

FROM node:26-alpine AS builder
WORKDIR /app

COPY frontend/package.json frontend/package-lock.json ./frontend/
RUN cd frontend && npm ci

COPY frontend ./frontend
RUN --mount=type=bind,source=.,target=/src \
    if [ -d /src/contracts ]; then cp -r /src/contracts ./contracts; fi
RUN cd frontend && npm run build

FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY frontend/nginx-security-headers.conf /etc/nginx/snippets/security-headers.conf
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/frontend/dist /usr/share/nginx/html

EXPOSE 8080
CMD ["nginx", "-g", "daemon off;"]
