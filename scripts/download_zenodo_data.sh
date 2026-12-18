#!/bin/bash
set -e

mkdir -p 25373687
cd 25373687

zenodo_get 25373687 -w urls.txt

while IFS= read -r url; do
    curl -fLJO --progress-bar "$url"
done < urls.txt

shopt -s nullglob
for file in *.zip; do
    unzip -n "$file"
done