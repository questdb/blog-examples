#!/bin/sh
# Load the generated project into FUXA once its API answers.
set -e
curl -sf --retry 60 --retry-delay 2 --retry-all-errors -o /dev/null http://fuxa:1881/api/settings
curl -sf -X POST -H "Content-Type: application/json" \
  --data @/fuxa/project.json http://fuxa:1881/api/project
echo "FUXA project loaded"
