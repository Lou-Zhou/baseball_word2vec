library(baseballr)

dfs <- purrr::map(
  2022:2026,
  function(i) fg_batter_leaders(startseason = i, endseason = i)
) |>
  purrr::list_rbind()

write.csv(dfs, "/Users/louzhou/Documents/Classes/SMGT435/Final_Project/baseball_word2vec/data/player_data.csv")
