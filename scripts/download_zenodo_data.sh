#!/bin/bash
set -e

mkdir -p 21509100
cd 21509100

zenodo_get 21509100 -w urls.txt

while IFS= read -r url; do
    curl -fLJO --progress-bar "$url"
done < urls.txt

shopt -s nullglob
for file in *.zip; do
    unzip -n "$file"
done