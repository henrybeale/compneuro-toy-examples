%% create some tuning functions 
M = 50;
prefs = -pi:2*pi/M:pi-2*pi/M;  % neuron tuning centres
kappa = 2; 
gain = 10;  % maximum tuning response

% circular tuning function 
g = @(x, kappa) exp(kappa*cos(x) - kappa);

x = linspace(-pi,pi,200);

clf
plot(x, gain*g(prefs'-x, kappa))
title('Neuron tuning')

%% generate spikes 
% vector of stimuli
thetas = linspace(-pi,pi,100);

% get the spike rate from the model
R = gain*g(prefs'-thetas, kappa);

% sample independent poisson spikes with model rate
spikes = poissrnd(R);

clf
nexttile
plot(prefs, R(:,30),'.')
title('Model predicted spike rates for example stimulus')

nexttile
plot(prefs, spikes(:,30),'.')
title('random spikes')

%% Bayesian decoding
% set up a dense grid of candidate orientations
ori_grid = linspace(-pi,pi,1000);

% for each candidate orientation, use the generative model to get the
% predicted poisson rate under the model
lam = gain*g(prefs'-ori_grid,kappa);  % [M neurons x ori]

% loop stimuli
liks = nan(numel(thetas),M,numel(ori_grid));
for n = 1:numel(thetas)  
    % find the likelihood of the observed spike rate, for each candidate
    % orientation
    for k = 1:numel(ori_grid)
        liks(n,:,k) = poisspdf(spikes(:,n),lam(:,k));
    end
end

% we now have the likelihood of M neurons' observed spikes given the
% model's predicted spike rate for all candidate orientations on the grid.
% [stims x neurons x oris]
size(liks)

% multiply the likelihood over single neurons within the population to get
% the joint likelihood of M neurons' spiking for candidate oris (in
% practice sum over logs for stability). under bayes rule this is also the
% posterior if we use a flat prior over orientation.
log_posterior = squeeze(sum(log(liks),2));
posterior = exp(log_posterior) ./ sum(exp(log_posterior),2);  % normalise to probability distribution

% a bayes estimator will use the posterior calculated for each set of
% simulated spikes to derive an estimate. this can be done through choosing
% the orientation with highest probability (aka maximum a posteriori; MAP)
% ...
[~,ind] = max(posterior,[],2);  % indices per set of spikes
map_estimate = ori_grid(ind);
 
% ... or by selecting the orientation that minimises an integral over the
% posterior weighted by a loss function. the loss function places a
% constraint on choosing an orientation that is far from the true stimulus
% that generated the spikes. the integral is done to compute the
% expectation or average of loss accounting for the posterior probability
% of that stimulus
p = 2;  % squared loss
loss = (1-cos(ori_grid'-ori_grid)).^(p/2);  % compute the cosine error distance between all oris

weighted_loss = posterior*loss;  % sum using dot product 
[~,ind] = min(weighted_loss,[],2);
thetaHat = ori_grid(ind);
    
clf
nexttile
plot(prefs, spikes(:,30),'.')
title('simulated spikes for an orientation')

nexttile
plot(ori_grid, exp(log_posterior(30,:)))
xline(map_estimate(30),'r')
legend({'posterior','MAP estimate'})
title('posterior over the generating stimulus')

nexttile
plot(ori_grid, weighted_loss(30,:))
xline(thetaHat(30))
legend({'loss surface','L2 estimate'})
title('Bayes estimator')

%% here is some better code
% this version is vectorised and has multiple repeats of drawing spikes for
% the same stimulus. it also computes the unnormalised log poisson
% likelihood directly because it is safer+faster. the point is that for any
% generative model of spikes, you can invert the model statistically to
% find a Bayes estimate of the stimulus that generated the spikes, simply
% by using the generative model as a likelihood.

sumLam = sum(lam,1);  % precompute

niter = 500; 
thetaHats = nan(niter,numel(thetas));
for n = 1:niter
    % sample spikes from the model
    R = gain*g(prefs'-thetas,kappa);  
    Rs = poissrnd(R);

    % use equation for poisson log likelihood
    loglik = Rs' * log(lam+1e-16) - sumLam;
    lik = exp(loglik-max(loglik,[],2));  % numerically safe 
    lik = lik ./ sum(lik,2);  % softmax normalise
    [~,ind] = min(lik*loss,[],2);  % argmin over bayes estimator
    thetaHats(n,:) = ori_grid(ind);
end

clf
nexttile
scatter(thetas, thetaHats(1:5,:),'.')
xlabel('True stimulus')
ylabel('Bayes estimate from spikes')