#!/bin/bash
# Make the server's TLS identity for the phone, in certs/.
#   ./scripts/make_cert.sh [label]
#
# Two certificates, the ordinary arrangement that every TLS stack accepts:
#   certs/ca.crt, ca.key          our own certificate authority
#   certs/server.crt, server.key  the server's certificate, signed by that CA
#
# The phone trusts ca.crt and nothing else, so only a server holding
# server.key (signed by ca.key) can complete a handshake with it. The label
# is just a name inside the certificates; it does not have to match
# SERVER_HOST, because the phone checks the signature, not the name.
#
# After running this: copy certs/ca.crt to rusty/src/phone/server_cert.pem
# and rebuild the Pi. The modem picks up the new one by itself. The two .key
# files are the secrets and never leave this machine.
set -e
name="${1:-screenless-phone}"
cd "$(dirname "$0")/.." && mkdir -p certs && cd certs
if [[ "$name" =~ ^[0-9.]+$ ]]; then san="IP:$name"; else san="DNS:$name"; fi

# RSA 2048 + SHA-256 throughout: the safest choice for the SIM7600's old TLS stack.
openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 3650 \
    -keyout ca.key -out ca.crt -subj "/CN=$name CA" \
    -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign"

openssl req -newkey rsa:2048 -sha256 -nodes -keyout server.key -out server.csr -subj "/CN=$name"
extensions="$(mktemp)"
printf 'basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=%s\n' "$san" > "$extensions"
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -sha256 -days 825 \
    -extfile "$extensions" -out server.crt
rm -f server.csr ca.srl "$extensions"
chmod 600 ca.key server.key
echo "wrote certs/ca.crt, ca.key, server.crt, server.key for $name"
