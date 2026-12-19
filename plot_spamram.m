%% Plot essenziali benchmark SpaMRAM
clear; clc; close all;
load('results_spamram.mat'); % N_list, k_ratios, t_list, time_res, nnz_res DA GENERARE CON test_spamram.m

% Indici fissi
[~, iT_fix] = min(abs(t_list - 0.4));   % t più vicino a 0.4
iN_fix = length(N_list);                % dimensione n più grande
iK_fix = ceil(length(k_ratios) / 2);    % sparsità intermedia

%% 1) Tempo vs k (sparsità rho), con n max e t = 0.4
figure('Color', 'w');
plot(k_ratios * 100, squeeze(time_res(iN_fix, :, iT_fix)), '-o', 'LineWidth', 1.6);
grid on;
xlabel('Sparsità \rho [%]');
ylabel('Tempo [s]');
title(sprintf('Tempo vs k  (n = %d, t = %.1f)', N_list(iN_fix), t_list(iT_fix)));

%% 2) Tempo vs n (dimensione), con rho intermedia e t = 0.4
figure('Color', 'w');
plot(N_list, squeeze(time_res(:, iK_fix, iT_fix)), '-s', 'LineWidth', 1.6);
grid on;
xlabel('Dimensione n');
ylabel('Tempo [s]');
title(sprintf('Tempo vs n  (\\rho = %.1f%%, t = %.1f)', k_ratios(iK_fix)*100, t_list(iT_fix)));

%% 3) Tempo vs t, con n max e rho intermedia
figure('Color', 'w');
plot(t_list, squeeze(time_res(iN_fix, iK_fix, :)), '-^', 'LineWidth', 1.6);
grid on;
xlabel('Parametro t');
ylabel('Tempo [s]');
title(sprintf('Tempo vs t  (n = %d, \\rho = %.1f%%)', N_list(iN_fix), k_ratios(iK_fix)*100));
