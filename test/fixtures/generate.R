# Reference values from R's BayesFactor package for test/defaulttests.jl.
#
# Run by hand from the repository root:
#
#     Rscript test/fixtures/generate.R
#
# It writes test/fixtures/bayesfactor_r.toml. The script does not use R's random number
# generator: every data set is a fixed formula, and the data that a test needs are written
# into the file, so the Julia tests read everything from it. CI never runs R.
#
# Each fixture has `status = "ok"` with R's log Bayes factor, or `status = "failure"` when R
# returned NA, a non-finite value, a warning or an error, with R's messages. A failure has
# no `logbf`; the Julia tests check those cases against a BigFloat evaluation instead.
# `error` and `method` are R's own and are kept as metadata only: `error` is the proportional
# error R reports, `method` is ttest.tstat's method, or the model type of the BFBayesFactor
# object for the other calls.
#
# `flags` below marks fixtures where R's value is wrong: the Julia value agrees with an
# independent BigFloat evaluation and R's does not. Flagged fixtures stay in the file with
# the reason and that reference value (`reference_logbf`); the Julia tests exclude them from
# the comparison with R and compare with the reference instead.

suppressPackageStartupMessages(library(BayesFactor))

out_file <- file.path("test", "fixtures", "bayesfactor_r.toml")

# From the BigFloat quadrature of Rouder et al. (2009) eq. 1 over g in test/defaulttests.jl
# (`jzs_reference`), 128-bit precision. R's own error estimate for these is far smaller
# than its actual error.
flags <- list()
flags[["tstat t=0.5 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00018 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -5.5107043996279055)
flags[["tstat t=1.5 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -4.5107468949892082)
flags[["tstat t=2.5 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 9.2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -2.5108918786139078)
flags[["tstat t=4 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 5.6e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.3634196423796565)
flags[["tstat t=8 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 26.353104605087161)
flags[["tstat t=20 n1=2 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00076 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.0110490207416694)
flags[["tstat t=20 n1=3 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00011 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.5896420132972184)
flags[["tstat t=20 n1=5 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00063 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 6.0672523729191203)
flags[["tstat t=20 n1=10 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 8.4e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 13.779956797991952)
flags[["tstat t=20 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 3.7e-06 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 193.95938757552517)
flags[["tstat t=20 n1=2 n2=2 rscale=0.7071"]] <- list(reason = "R differs by 0.0001 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.1332278835729732)
flags[["tstat t=20 n1=3 n2=5 rscale=0.7071"]] <- list(reason = "R differs by 0.00032 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 8.6944264850588091)
flags[["tstat t=40 n1=2 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00076 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.1940139360845339)
flags[["tstat t=40 n1=3 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.3010414268968367)
flags[["tstat t=40 n1=5 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 8.1278863860677841)
flags[["tstat t=40 n1=10 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.0047 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 19.247779554142642)
flags[["tstat t=40 n1=30 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 54.203599994556903)
flags[["tstat t=40 n1=100 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.0001 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 136.46647480169582)
flags[["tstat t=40 n1=1000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.00024 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 473.2968227129623)
flags[["tstat t=40 n1=10000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.021 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.40696069242813)
flags[["tstat t=40 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.009 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 788.00813548007761)
flags[["tstat t=40 n1=2 n2=2 rscale=0.7071"]] <- list(reason = "R differs by 0.00012 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.7996277045620936)
flags[["tstat t=40 n1=3 n2=5 rscale=0.7071"]] <- list(reason = "R differs by 0.0042 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 12.113199908588177)
flags[["tstat t=40 n1=10 n2=10 rscale=0.7071"]] <- list(reason = "R differs by 0.004 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 35.648582214892826)
flags[["tstat t=40 n1=20 n2=15 rscale=0.7071"]] <- list(reason = "R differs by 0.0027 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 59.482306904855051)
flags[["tstat t=40 n1=50 n2=200 rscale=0.7071"]] <- list(reason = "R differs by 0.00076 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 243.93722821361405)
flags[["tstat t=40 n1=1000 n2=30 rscale=0.7071"]] <- list(reason = "R differs by 0.00024 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 476.643208302576)
flags[["tstat t=40 n1=5000 n2=5000 rscale=0.7071"]] <- list(reason = "R differs by 0.022 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.54878585122458)
flags[["tstat t=0.5 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00018 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -5.8572654910171025)
flags[["tstat t=1.5 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -4.8572879899276185)
flags[["tstat t=2.5 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 9.2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -2.8573929842489605)
flags[["tstat t=4 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 5.6e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.017015990577057)
flags[["tstat t=8 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 26.007180310904683)
flags[["tstat t=20 n1=2 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00089 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.1946115380313695)
flags[["tstat t=20 n1=3 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.8729963181177434)
flags[["tstat t=20 n1=5 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00065 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 6.3925015702752157)
flags[["tstat t=20 n1=10 n2=0 rscale=1"]] <- list(reason = "R differs by 8.7e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 14.108029285771487)
flags[["tstat t=20 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 3.7e-06 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 193.61679958150867)
flags[["tstat t=20 n1=2 n2=2 rscale=1"]] <- list(reason = "R differs by 0.00012 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.4212916662506809)
flags[["tstat t=20 n1=3 n2=5 rscale=1"]] <- list(reason = "R differs by 0.00032 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 9.0358784723735077)
flags[["tstat t=40 n1=2 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00086 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.4059960989443461)
flags[["tstat t=40 n1=3 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00014 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.6152704698458624)
flags[["tstat t=40 n1=5 n2=0 rscale=1"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 8.4686601709196427)
flags[["tstat t=40 n1=10 n2=0 rscale=1"]] <- list(reason = "R differs by 0.0047 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 19.589679504915129)
flags[["tstat t=40 n1=30 n2=0 rscale=1"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 54.539849988275499)
flags[["tstat t=40 n1=100 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00012 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 136.78223358445899)
flags[["tstat t=40 n1=1000 n2=0 rscale=1"]] <- list(reason = "R differs by 0.00023 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 473.4291506449843)
flags[["tstat t=40 n1=10000 n2=0 rscale=1"]] <- list(reason = "R differs by 0.021 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.18956734538995)
flags[["tstat t=40 n1=100000 n2=0 rscale=1"]] <- list(reason = "R differs by 0.009 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 787.67719509925132)
flags[["tstat t=40 n1=2 n2=2 rscale=1"]] <- list(reason = "R differs by 0.00012 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.1159437280026951)
flags[["tstat t=40 n1=3 n2=5 rscale=1"]] <- list(reason = "R differs by 0.0042 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 12.458572666512788)
flags[["tstat t=40 n1=10 n2=10 rscale=1"]] <- list(reason = "R differs by 0.0041 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 35.993275697156989)
flags[["tstat t=40 n1=20 n2=15 rscale=1"]] <- list(reason = "R differs by 0.0027 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 59.825933376649878)
flags[["tstat t=40 n1=50 n2=200 rscale=1"]] <- list(reason = "R differs by 0.00075 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 244.27133429867698)
flags[["tstat t=40 n1=1000 n2=30 rscale=1"]] <- list(reason = "R differs by 0.00024 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 476.98073831940292)
flags[["tstat t=40 n1=5000 n2=5000 rscale=1"]] <- list(reason = "R differs by 0.021 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.53137591059919)
flags[["tstat t=0.5 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00018 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -6.2038328315681506)
flags[["tstat t=1.5 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -5.2038453313160771)
flags[["tstat t=2.5 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 9.2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -3.203930328212043)
flags[["tstat t=4 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 5.6e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.670527385312695)
flags[["tstat t=8 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 25.660931546138521)
flags[["tstat t=20 n1=2 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.001 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.378441235569736)
flags[["tstat t=20 n1=3 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00014 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.1449198629883952)
flags[["tstat t=20 n1=5 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00066 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 6.7034360264585189)
flags[["tstat t=20 n1=10 n2=0 rscale=1.414"]] <- list(reason = "R differs by 6.5e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 14.419440429637326)
flags[["tstat t=20 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 3.7e-06 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 193.27222488055457)
flags[["tstat t=20 n1=2 n2=2 rscale=1.414"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.7081847248097004)
flags[["tstat t=20 n1=3 n2=5 rscale=1.414"]] <- list(reason = "R differs by 0.00032 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 9.3726981158675979)
flags[["tstat t=40 n1=2 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00098 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.621504601411784)
flags[["tstat t=40 n1=3 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00015 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.9235350302916858)
flags[["tstat t=40 n1=5 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.0031 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 8.8047403466703411)
flags[["tstat t=40 n1=10 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.0047 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 19.927033028131795)
flags[["tstat t=40 n1=30 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 54.866141479750468)
flags[["tstat t=40 n1=100 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00014 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 137.06999454399099)
flags[["tstat t=40 n1=1000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.00023 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 473.44976451932092)
flags[["tstat t=40 n1=10000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.021 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 736.914462472281)
flags[["tstat t=40 n1=100000 n2=0 rscale=1.414"]] <- list(reason = "R differs by 0.009 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 787.33853118242143)
flags[["tstat t=40 n1=2 n2=2 rscale=1.414"]] <- list(reason = "R differs by 0.00013 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.4319369642849527)
flags[["tstat t=40 n1=3 n2=5 rscale=1.414"]] <- list(reason = "R differs by 0.0042 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 12.802771742417962)
flags[["tstat t=40 n1=10 n2=10 rscale=1.414"]] <- list(reason = "R differs by 0.0041 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 36.336102987598053)
flags[["tstat t=40 n1=20 n2=15 rscale=1.414"]] <- list(reason = "R differs by 0.0027 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 60.166642495017904)
flags[["tstat t=40 n1=50 n2=200 rscale=1.414"]] <- list(reason = "R differs by 0.00075 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 244.59343892496102)
flags[["tstat t=40 n1=1000 n2=30 rscale=1.414"]] <- list(reason = "R differs by 0.00024 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 477.309468546451)
flags[["tstat t=40 n1=5000 n2=5000 rscale=1.414"]] <- list(reason = "R differs by 0.021 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.40172167716401)
flags[["tstat t=0.5 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00017 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -4.6534190295590205)
flags[["tstat t=1.5 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00012 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -3.6536435998080337)
flags[["tstat t=2.5 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 8.8e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -1.6541525902404703)
flags[["tstat t=4 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 5.3e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 3.2192724618139255)
flags[["tstat t=8 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 1.9e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 27.204609685872732)
flags[["tstat t=20 n1=2 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00048 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 0.60348665609164309)
flags[["tstat t=20 n1=3 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00011 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.8808480787916879)
flags[["tstat t=20 n1=5 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00061 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 5.2340656044537273)
flags[["tstat t=20 n1=10 n2=0 rscale=0.3"]] <- list(reason = "R differs by 8.4e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 12.938290524683641)
flags[["tstat t=20 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 3.6e-06 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 194.78120048518633)
flags[["tstat t=20 n1=2 n2=2 rscale=0.3"]] <- list(reason = "R differs by 9.3e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.4520783585310673)
flags[["tstat t=20 n1=3 n2=5 rscale=0.3"]] <- list(reason = "R differs by 0.0003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 7.8416328320080533)
flags[["tstat t=40 n1=2 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00051 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 0.72444834576320127)
flags[["tstat t=40 n1=3 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00012 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.5208285333754605)
flags[["tstat t=40 n1=5 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 7.2761874198254981)
flags[["tstat t=40 n1=10 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.0047 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 18.39424623086499)
flags[["tstat t=40 n1=30 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.003 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 53.354760238585634)
flags[["tstat t=40 n1=100 n2=0 rscale=0.3"]] <- list(reason = "R differs by 8.9e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 135.63510588507398)
flags[["tstat t=40 n1=1000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.00025 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 472.65776026889159)
flags[["tstat t=40 n1=10000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.022 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.52099916613258)
flags[["tstat t=40 n1=100000 n2=0 rscale=0.3"]] <- list(reason = "R differs by 0.0091 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 788.73338275762899)
flags[["tstat t=40 n1=2 n2=2 rscale=0.3"]] <- list(reason = "R differs by 0.00011 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 2.0371227787005814)
flags[["tstat t=40 n1=3 n2=5 rscale=0.3"]] <- list(reason = "R differs by 0.0042 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 11.256801681365081)
flags[["tstat t=40 n1=10 n2=10 rscale=0.3"]] <- list(reason = "R differs by 0.004 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 34.792728180167394)
flags[["tstat t=40 n1=20 n2=15 rscale=0.3"]] <- list(reason = "R differs by 0.0027 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 58.627331805330485)
flags[["tstat t=40 n1=50 n2=200 rscale=0.3"]] <- list(reason = "R differs by 0.00076 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 243.09017215095977)
flags[["tstat t=40 n1=1000 n2=30 rscale=0.3"]] <- list(reason = "R differs by 0.00024 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 475.7932868873616)
flags[["tstat t=40 n1=5000 n2=5000 rscale=0.3"]] <- list(reason = "R differs by 0.023 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 737.13812354011441)
flags[["tstat t=-40 n1=5000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 1.2e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 689.56818371992472)
flags[["tstat t=-40 n1=5000 n2=0 rscale=0.05"]] <- list(reason = "R differs by 1.3e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 687.85414849503059)
flags[["tstat t=300 n1=10 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 0.043 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 35.341314186742764)
flags[["tstat t=300 n1=10 n2=0 rscale=0.05"]] <- list(reason = "R differs by 0.043 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 32.692238429776921)
flags[["tstat t=300 n1=10 n2=12 rscale=0.7071"]] <- list(reason = "R differs by 0.0062 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 77.246167780557712)
flags[["tstat t=300 n1=10 n2=12 rscale=0.05"]] <- list(reason = "R differs by 0.0062 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 74.597044572714026)
flags[["tstat t=3 n1=100000 n2=0 rscale=0.7071"]] <- list(reason = "R differs by 7.6e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = -1.1360379529097819)
flags[["tstat t=3 n1=100000 n2=0 rscale=0.05"]] <- list(reason = "R differs by 3.6e-05 from a BigFloat quadrature; Julia agrees with it within 1e-12", reference = 1.4746501570768513)

# Doubles with 17 significant digits, always with a decimal point or an exponent, so that
# TOML reads them as floats.
fmt <- function(v) {
  stopifnot(all(is.finite(v)))
  s <- sprintf("%.17g", v)
  ifelse(grepl("[.e]", s), s, paste0(s, ".0"))
}
quote_str <- function(s) {
  s <- gsub("\\\\", "\\\\\\\\", s)
  s <- gsub("\"", "\\\\\"", s)
  s <- gsub("\n", " ", s)
  paste0("\"", s, "\"")
}
fmt_array <- function(v) paste0("[", paste(fmt(v), collapse = ", "), "]")
fmt_int <- function(v) {
  stopifnot(v == round(v))
  sprintf("%.0f", v)
}

# Run expr; collect warnings and an error message instead of stopping.
capture <- function(expr) {
  msgs <- character(0)
  value <- tryCatch(
    withCallingHandlers(expr, warning = function(w) {
      msgs <<- c(msgs, paste("warning:", conditionMessage(w)))
      invokeRestart("muffleWarning")
    }),
    error = function(e) {
      msgs <<- c(msgs, paste("error:", conditionMessage(e)))
      NULL
    }
  )
  list(value = value, msgs = msgs)
}

lines <- character(0)
emit <- function(...) lines <<- c(lines, paste0(...))
counts <- list()

# One fixture. `inputs` is a named list of already formatted TOML values.
record <- function(table, id, inputs, res, logbf, error, method) {
  ok <- length(res$msgs) == 0 && !is.null(logbf) && length(logbf) == 1 &&
    is.finite(logbf)
  emit("")
  emit("[[", table, "]]")
  emit("id = ", quote_str(id))
  for (k in names(inputs)) emit(k, " = ", inputs[[k]])
  if (ok) {
    emit("status = \"ok\"")
    emit("logbf = ", fmt(logbf))
  } else {
    emit("status = \"failure\"")
    said <- res$msgs
    if (!is.null(logbf) && length(logbf) == 1 && !is.finite(logbf)) {
      said <- c(paste("returned", logbf), said)
    }
    emit("r_said = ", quote_str(paste(said, collapse = "; ")))
  }
  if (!is.null(error) && length(error) == 1 && is.finite(error)) emit("error = ", fmt(error))
  if (!is.null(method)) emit("method = ", quote_str(method))
  if (!is.null(flags[[id]])) {
    emit("flagged = true")
    emit("flag_reason = ", quote_str(flags[[id]]$reason))
    emit("reference_logbf = ", fmt(flags[[id]]$reference))
  }
  key <- paste(table, if (ok) "ok" else "failure")
  counts[[key]] <<- (if (is.null(counts[[key]])) 0 else counts[[key]]) + 1
}

# Values from a BFBayesFactor object.
from_bf <- function(res) {
  if (is.null(res$value)) return(list(logbf = NULL, error = NULL, method = NULL))
  b <- res$value
  e <- extractBF(b, logbf = TRUE)
  list(logbf = e$bf, error = e$error, method = b@numerator[[1]]@type)
}

# A data set of length n with mean m and spread s, from a fixed formula.
pseudo <- function(n, m = 0, s = 1, k = 1) {
  round(m + s * sin(2.17 * seq_len(n) + k) + 0.3 * s * cos(5.3 * seq_len(n) * k), 4)
}

# Two vectors of length n with Pearson correlation r (up to rounding), from fixed formulas:
# x standardised, z made orthogonal to 1 and x, and y = r x + √(1 − r²) z.
correlated <- function(n, r) {
  x <- sin(seq_len(n))
  z <- cos(1.7 * seq_len(n))
  x <- (x - mean(x)) / sd(x)
  z <- z - mean(z)
  z <- z - sum(z * x) / sum(x * x) * x
  z <- z / sd(z)
  list(x = x, y = r * x + sqrt(1 - r^2) * z)
}

named <- function(s) if (is.character(s)) quote_str(s) else NULL

# ---------------------------------------------------------------------------------------
# t-test from the t statistic: ttest.tstat(t, n1, n2, rscale, simple = FALSE) returns a
# list with bf (natural log), properror and method.

t_scales <- c(sqrt(2) / 2, 1, sqrt(2), 0.3)
t_values <- c(0, 0.5, 1.5, 2.5, 4, 8, 20, 40)
one_n <- c(2, 3, 5, 10, 30, 100, 1000, 10000, 100000)
two_n <- list(c(1, 2), c(2, 2), c(3, 5), c(10, 10), c(20, 15), c(50, 200), c(1000, 30),
              c(5000, 5000))
tstat_case <- function(t, n1, n2, r) {
  id <- sprintf("tstat t=%g n1=%d n2=%d rscale=%.4g", t, n1, n2, r)
  res <- capture(ttest.tstat(t = t, n1 = n1, n2 = n2, rscale = r, simple = FALSE))
  v <- res$value
  record("ttest", id,
         list(source = quote_str("ttest.tstat"), t = fmt(t), n1 = fmt_int(n1), n2 = fmt_int(n2),
              rscale = fmt(r)),
         res, v$bf, v$properror, v$method)
}
for (r in t_scales) for (t in t_values) {
  for (n in one_n) tstat_case(t, n, 0, r)
  for (nn in two_n) tstat_case(t, nn[1], nn[2], r)
}
# Negative t, large t, and small scales.
for (cs in list(c(-2.5, 20, 0), c(-2.5, 20, 15), c(-40, 5000, 0), c(300, 10, 0),
                c(300, 10, 12), c(1000, 100000, 0), c(3, 100000, 0), c(2, 3, 0))) {
  for (r in c(sqrt(2) / 2, 0.05)) tstat_case(cs[1], cs[2], cs[3], r)
}

# t-test from data: ttestBF, values through extractBF(bf, logbf = TRUE). `extra` is a named
# list of formatted TOML values written before the others.
ttestbf_case <- function(id, x, y = NULL, mu = 0, paired = FALSE, rscale, extra = list()) {
  res <- capture(if (is.null(y)) {
    ttestBF(x = x, mu = mu, rscale = rscale)
  } else {
    ttestBF(x = x, y = y, paired = paired, rscale = rscale)
  })
  v <- from_bf(res)
  r <- if (is.character(rscale)) c(medium = sqrt(2) / 2, wide = 1, ultrawide = sqrt(2))[[rscale]] else rscale
  inputs <- list(source = quote_str("ttestBF"),
                 kind = quote_str(if (is.null(y)) "one-sample" else if (paired) "paired" else "two-sample"),
                 x = fmt_array(x))
  if (!is.null(y)) inputs$y <- fmt_array(y)
  if (is.null(y)) inputs$mu <- fmt(mu)
  inputs$rscale <- fmt(r)
  if (is.character(rscale)) inputs$rscale_name <- quote_str(rscale)
  record("ttest", id, c(extra, inputs), res, v$logbf, v$error, v$method)
}
for (s in list("medium", "wide", "ultrawide", 0.3)) {
  sname <- if (is.character(s)) s else sprintf("%.4g", s)
  for (n in c(2, 5, 8, 20, 100)) {
    for (mu in c(0, 0.5, -1)) {
      ttestbf_case(sprintf("ttestBF one-sample n=%d mu=%g rscale=%s", n, mu, sname),
                   pseudo(n, 0.4, 1, 1), mu = mu, rscale = s)
    }
    ttestbf_case(sprintf("ttestBF paired n=%d rscale=%s", n, sname),
                 pseudo(n, 0.6, 1, 2), pseudo(n, 0.2, 1.3, 3), paired = TRUE, rscale = s)
  }
  for (nn in list(c(2, 2), c(3, 7), c(12, 5), c(40, 25), c(150, 60))) {
    ttestbf_case(sprintf("ttestBF two-sample n1=%d n2=%d rscale=%s", nn[1], nn[2], sname),
                 pseudo(nn[1], 0.5, 1, 4), pseudo(nn[2], 0, 1.5, 5), rscale = s)
  }
}

# ---------------------------------------------------------------------------------------
# Proportion test: proportionBF(y, N, p, rscale).

prop_counts <- list(c(0, 1), c(1, 1), c(0, 10), c(3, 10), c(10, 10), c(7, 20), c(55, 100),
                    c(0, 1000), c(512, 1000), c(900, 1000), c(9000, 10000),
                    c(48900, 100000), c(50000, 100000), c(0, 100000), c(100000, 100000))
for (s in list("medium", "wide", "ultrawide", 0.2)) {
  sname <- if (is.character(s)) s else sprintf("%.4g", s)
  r <- if (is.character(s)) c(medium = 1 / 2, wide = sqrt(2) / 2, ultrawide = 1)[[s]] else s
  for (p0 in c(0.5, 0.25, 0.9, 0.01)) for (yn in prop_counts) {
    id <- sprintf("proportionBF y=%d n=%d p0=%g rscale=%s", yn[1], yn[2], p0, sname)
    res <- capture(proportionBF(y = yn[1], N = yn[2], p = p0, rscale = s))
    v <- from_bf(res)
    inputs <- list(y = fmt_int(yn[1]), n = fmt_int(yn[2]), p0 = fmt(p0), rscale = fmt(r))
    if (is.character(s)) inputs$rscale_name <- quote_str(s)
    record("proportion", id, inputs, res, v$logbf, v$error, v$method)
  }
}

# ---------------------------------------------------------------------------------------
# Correlation test: correlationBF(y, x, rscale). R takes data, so each case is a data set
# with the target correlation; the file records R's cor(x, y), and the data for n ≤ 50.

for (s in list("medium", "wide", "ultrawide", 0.2)) {
  sname <- if (is.character(s)) s else sprintf("%.4g", s)
  k <- if (is.character(s)) c(medium = 1 / 3, wide = sqrt(3) / 3, ultrawide = 1)[[s]] else s
  for (n in c(3, 4, 5, 10, 20, 50, 100, 500, 2000)) {
    for (target in c(0, 0.05, -0.2, 0.3, 0.5, -0.7, 0.9, -0.95, 0.99)) {
      d <- correlated(n, target)
      id <- sprintf("correlationBF n=%d r=%g rscale=%s", n, target, sname)
      res <- capture(correlationBF(y = d$y, x = d$x, rscale = s))
      v <- from_bf(res)
      inputs <- list(n = fmt_int(n), r = fmt(cor(d$x, d$y)), rscale = fmt(k))
      if (is.character(s)) inputs$rscale_name <- quote_str(s)
      if (n <= 50) {
        inputs$x <- fmt_array(d$x)
        inputs$y <- fmt_array(d$y)
      }
      record("correlation", id, inputs, res, v$logbf, v$error, v$method)
    }
  }
}

# ---------------------------------------------------------------------------------------
# Textbook data sets: data from R's datasets package, with the calls of the BayesFactor
# manual and vignette where they have one. Each fixture names its data set in `dataset`
# and the R call in `call`, and records the data. They come after the correlation table,
# so each table gains entries at its end.

textbook <- function(dataset, call) list(dataset = quote_str(dataset), call = quote_str(call))

# sleep: extra hours of sleep for ten patients under two drugs (group), paired by ID. The
# paired test is the example in ?ttestBF; the vignette runs the same test on the
# differences.
stopifnot(all(sleep$ID[sleep$group == 1] == 1:10), all(sleep$ID[sleep$group == 2] == 1:10))
sleep1 <- sleep$extra[sleep$group == 1]
sleep2 <- sleep$extra[sleep$group == 2]
# ToothGrowth: tooth length (len) by supplement type (supp, OJ or VC), 30 animals each.
# For this and chickwts, ttestBF's formula interface (len ~ supp) gave the same value as
# the two vectors in R 4.5.3 with BayesFactor 0.9.12-4.8.
tooth_oj <- ToothGrowth$len[ToothGrowth$supp == "OJ"]
tooth_vc <- ToothGrowth$len[ToothGrowth$supp == "VC"]
# chickwts: the vignette's two-sample example, weight for the feeds horsebean and linseed.
chick_hb <- chickwts$weight[chickwts$feed == "horsebean"]
chick_ls <- chickwts$weight[chickwts$feed == "linseed"]
for (s in c("medium", "wide", "ultrawide")) {
  ttestbf_case(sprintf("textbook sleep paired rscale=%s", s), sleep1, sleep2, paired = TRUE,
               rscale = s,
               extra = textbook("datasets::sleep",
                                sprintf("ttestBF(x = sleep$extra[sleep$group == 1], y = sleep$extra[sleep$group == 2], paired = TRUE, rscale = \"%s\")", s)))
  ttestbf_case(sprintf("textbook sleep two-sample rscale=%s", s), sleep1, sleep2, rscale = s,
               extra = textbook("datasets::sleep",
                                sprintf("ttestBF(x = sleep$extra[sleep$group == 1], y = sleep$extra[sleep$group == 2], rscale = \"%s\")", s)))
  ttestbf_case(sprintf("textbook sleep differences rscale=%s", s), sleep1 - sleep2, rscale = s,
               extra = textbook("datasets::sleep",
                                sprintf("ttestBF(x = sleep$extra[sleep$group == 1] - sleep$extra[sleep$group == 2], rscale = \"%s\")", s)))
  ttestbf_case(sprintf("textbook ToothGrowth len by supp rscale=%s", s), tooth_oj, tooth_vc,
               rscale = s,
               extra = textbook("datasets::ToothGrowth",
                                sprintf("ttestBF(x = ToothGrowth$len[ToothGrowth$supp == \"OJ\"], y = ToothGrowth$len[ToothGrowth$supp == \"VC\"], rscale = \"%s\")", s)))
  ttestbf_case(sprintf("textbook chickwts horsebean linseed rscale=%s", s), chick_hb, chick_ls,
               rscale = s,
               extra = textbook("datasets::chickwts",
                                sprintf("ttestBF(x = chickwts$weight[chickwts$feed == \"horsebean\"], y = chickwts$weight[chickwts$feed == \"linseed\"], rscale = \"%s\")", s)))
}

# Proportions, at R's default scale "medium" (1/2): the example in ?proportionBF, and the
# vignette's Mendel example, 682 of 925 peas against p = 3/4.
for (cs in list(list(id = "textbook proportionBF example y=15 n=25 p0=0.5", y = 15, n = 25,
                     p0 = 0.5, dataset = "BayesFactor manual, ?proportionBF",
                     call = "proportionBF(y = 15, N = 25, p = .5)"),
                list(id = "textbook Mendel peas y=682 n=925 p0=0.75", y = 682, n = 925,
                     p0 = 0.75, dataset = "BayesFactor vignette, Mendel's peas",
                     call = "proportionBF(682, 682 + 243, p = 3/4)"))) {
  res <- capture(proportionBF(y = cs$y, N = cs$n, p = cs$p0))
  v <- from_bf(res)
  inputs <- c(textbook(cs$dataset, cs$call),
              list(y = fmt_int(cs$y), n = fmt_int(cs$n), p0 = fmt(cs$p0), rscale = fmt(1 / 2),
                   rscale_name = quote_str("medium")))
  record("proportion", cs$id, inputs, res, v$logbf, v$error, v$method)
}

# Correlations, at R's default scale "medium" (1/3): the example in ?correlationBF (iris)
# and mtcars mpg with weight.
for (cs in list(list(id = "textbook iris Sepal.Length Sepal.Width", dataset = "datasets::iris",
                     x = iris$Sepal.Width, y = iris$Sepal.Length,
                     call = "correlationBF(y = iris$Sepal.Length, x = iris$Sepal.Width)"),
                list(id = "textbook mtcars mpg wt", dataset = "datasets::mtcars",
                     x = mtcars$wt, y = mtcars$mpg,
                     call = "correlationBF(y = mtcars$mpg, x = mtcars$wt)"))) {
  res <- capture(correlationBF(y = cs$y, x = cs$x))
  v <- from_bf(res)
  inputs <- c(textbook(cs$dataset, cs$call),
              list(n = fmt_int(length(cs$x)), r = fmt(cor(cs$x, cs$y)), rscale = fmt(1 / 3),
                   rscale_name = quote_str("medium"), x = fmt_array(cs$x),
                   y = fmt_array(cs$y)))
  record("correlation", cs$id, inputs, res, v$logbf, v$error, v$method)
}

# ---------------------------------------------------------------------------------------

header <- c(
  "# Reference values from R's BayesFactor package, written by test/fixtures/generate.R.",
  "# Regenerate with that script; do not edit by hand (flags are set in the script).",
  paste0("r_version = ", quote_str(R.version.string)),
  paste0("bayesfactor_version = ", quote_str(as.character(packageVersion("BayesFactor")))),
  paste0("date = ", quote_str(format(Sys.Date(), "%Y-%m-%d")))
)
writeLines(c(header, lines), out_file)
for (k in sort(names(counts))) cat(k, counts[[k]], "\n")
