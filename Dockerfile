# ==========================================
# Stage 1: Build the C# projects
# ==========================================
ARG REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com
FROM ${REGISTRY}/dotnet/sdk:10.0 AS build
WORKDIR /src

# Copy dependency files and restore
COPY ["SolTTS.Web/SolTTS.Web.csproj", "SolTTS.Web/"]
COPY ["SolTTS.Core/SolTTS.Core.csproj", "SolTTS.Core/"]
COPY ["SolTTS.CLI/SolTTS.CLI.csproj", "SolTTS.CLI/"]
COPY ["Directory.Build.props", "./"]
COPY ["VERSION", "./"]
RUN dotnet restore "SolTTS.Web/SolTTS.Web.csproj"

# Copy all source code
COPY . .

# Compile and publish the Web project
WORKDIR "/src/SolTTS.Web"
RUN dotnet publish "SolTTS.Web.csproj" -c Release -o /app/publish /p:UseAppHost=false

# Prepare configuration files and V1 converter/verifier tooling
WORKDIR "/src"
RUN cp config.template.yaml /app/publish/config.template.yaml && \
    cp config.template.yaml /app/publish/config.yaml && \
    mkdir -p /app/publish/tools/converter && \
    cp tools/converter/*.py /app/publish/tools/converter/ && \
    cp -r tools/converter/templates /app/publish/tools/converter/ && \
    ( [ -f SolTTS.Core/third_party/README.md ] && cp SolTTS.Core/third_party/README.md /app/publish/tools/converter/GGML_README.md || true )

# ==========================================
# Stage 2: Final runtime environment (.NET 10, Python 3.12)
# ==========================================
ARG REGISTRY=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/mcr.microsoft.com
FROM ${REGISTRY}/dotnet/aspnet:10.0 AS final

# The resource bundle is required at build time. Provide resources-minimal (or another
# resources directory) explicitly:
#   docker build --build-arg RESOURCES_DIR=resources-minimal .
ARG RESOURCES_DIR=resources-minimal

WORKDIR /app

# Install system dependencies (Ubuntu Noble)
RUN sed -i 's/archive.ubuntu.com/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/ubuntu.sources && \
    sed -i 's/security.ubuntu.com/mirrors.tuna.tsinghua.edu.cn/g' /etc/apt/sources.list.d/ubuntu.sources || true && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Python environment for V1 conversion (CPU-only torch to keep the image small)
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    onnx numpy onnxsim onnxruntime && \
    pip install --no-cache-dir torch -f https://mirrors.aliyun.com/pytorch-wheels/cpu

# Copy the compiled application from the build stage
COPY --from=build /app/publish .

# Copy the core resource folder (required; override with --build-arg RESOURCES_DIR=...)
COPY ${RESOURCES_DIR} /app/resources

# Run as a non-root user
RUN groupadd --gid 10001 soltts && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin soltts && \
    mkdir -p /app/resources /data && \
    chown -R soltts:soltts /app

USER soltts

EXPOSE 5000
ENV ASPNETCORE_URLS=http://+:5000

# Persist loaded resources/config/avatars outside the container if desired:
#   -v soltts-resources:/app/resources
VOLUME ["/app/resources"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/healthz', timeout=3)" || exit 1

ENTRYPOINT ["dotnet", "sol-server.dll"]
