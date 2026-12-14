args <- commandArgs(trailingOnly=TRUE)
folder <- args[[1]]
.libPaths(c(file.path(folder, 'R-library'), .libPaths()))
library(harmony)
library(symphony)
library(jsonlite)
config <- fromJSON(file.path(folder,'config.json'))
meta <- read.csv(file.path(folder,'training.csv'), stringsAsFactors=FALSE)
z <- matrix(readBin(file.path(folder,'training-pca.bin'), 'double', n=nrow(meta)*config$dimension, size=8, endian='little'), nrow=config$dimension)
set.seed(config$seed)
obj <- harmony::RunHarmony(t(z), meta, 'dataset_id', theta=config$theta, sigma=config$sigma,
                          nclust=config$clusters, max.iter.harmony=30, return_object=TRUE, verbose=TRUE)
genes <- data.frame(symbol=paste0('dimension_',seq_len(config$dimension)),mean=0,stddev=1)
# The application supplies frozen, centered PCA coordinates directly. Identity
# loadings here document that this compressed reference consumes precomputed PCs.
ref <- symphony::buildReferenceFromHarmonyObj(obj, meta, genes, diag(config$dimension), do_umap=FALSE, verbose=TRUE)
saveRDS(ref,file.path(folder,'symphony-reference.rds'))
write_mat <- function(x,name) writeBin(as.double(t(as.matrix(x))),file.path(folder,name),size=8,endian='little')
write_mat(t(ref$centroids),'centroids.bin')
write_mat(ref$cache[[1]],'n-ref.bin')
write_mat(ref$cache[[2]],'c-ref.bin')
write_mat(t(ref$Z_corr),'training-harmony.bin')
# Official R numerical fixture, including independent technical query batches.
test <- t(z[,seq_len(min(400,ncol(z))),drop=FALSE])
labels <- rep(c('query_a','query_b'),length.out=nrow(test))
rq <- symphony:::soft_cluster(ref$centroids,symphony:::cosine_normalize_cpp(t(test),2),config$sigma)
xq <- rbind(1,as.numeric(labels=='query_a'),as.numeric(labels=='query_b'))
mapped <- symphony:::moe_correct_ref(t(test),xq,rq,as.matrix(ref$cache[[1]]),as.matrix(ref$cache[[2]]))
write_mat(t(mapped),'parity-mapped.bin')
write_json(list(harmony=as.character(packageVersion('harmony')),symphony=as.character(packageVersion('symphony')),
                clusters=nrow(ref$R),dimension=nrow(ref$Z_corr),training_cells=ncol(ref$Z_corr),
                theta=config$theta,sigma=config$sigma,seed=config$seed),file.path(folder,'fit-summary.json'),auto_unbox=TRUE,pretty=TRUE)
