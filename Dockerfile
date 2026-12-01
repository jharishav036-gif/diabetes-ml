FROM rocker/r-ver:4.5.3

## System libraries needed by the R packages used here
RUN apt-get update && apt-get install -y --no-install-recommends \
      libcurl4-openssl-dev libssl-dev libxml2-dev libfontconfig1-dev \
      libfreetype6-dev libpng-dev libtiff5-dev libjpeg-dev \
      libharfbuzz-dev libfribidi-dev libgit2-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /work

## Install exact package versions from the lockfile, then run the pipeline
RUN R -q -e 'install.packages("renv", repos = "https://cloud.r-project.org")'
COPY renv.lock .
RUN R -q -e 'renv::restore()'

COPY . .
CMD ["Rscript", "run_all.R"]
