classdef ukf_trainer

    properties 
        ukf_trainable_network_object
    end
    properties (Access = protected)
        
        P
        P_scale
        Q
        R
        weight_matrix_dimensions
        number_of_samples
        batch_size
        first_epoch_flag
        figure_handle
        best_weights
        best_average_error_over_validation_samples
        
    end
    
    properties (GetAccess = protected, SetAccess = immutable)
        
        training_inputs
        training_targets
        
    end
    
    methods
        
        %input and target samples are indexed with first dimension
        function ukf_trainer_object = ukf_trainer(ukf_trainable_network_object, batch_size_percentage, training_inputs, training_targets)
            
            ukf_trainer_object.ukf_trainable_network_object = ukf_trainable_network_object;
            ukf_trainer_object.training_inputs = training_inputs;
            ukf_trainer_object.training_targets = training_targets;
            
            number_of_weight_matrices = length(ukf_trainable_network_object.weights);
            ukf_trainer_object.weight_matrix_dimensions = cell(number_of_weight_matrices,1);
            for weight_matrix_index = 1:number_of_weight_matrices
                ukf_trainer_object.weight_matrix_dimensions{weight_matrix_index} = size(ukf_trainable_network_object.weights{weight_matrix_index});
            end
            compressed_weights = weight_packer(ukf_trainer_object.ukf_trainable_network_object.weights{:});
            total_number_of_weights = length(compressed_weights);
            
            ukf_trainer_object.number_of_samples = size(training_inputs, 1);
            ukf_trainer_object.batch_size = round(batch_size_percentage / 100 * ukf_trainer_object.number_of_samples);
    
            ukf_trainer_object.P_scale = 1;
            Q_scale = 0.001;
            R_scale = 1;
    
            ukf_trainer_object.P = ukf_trainer_object.P_scale * eye(total_number_of_weights);
            ukf_trainer_object.Q = Q_scale * eye(total_number_of_weights);
            ukf_trainer_object.R = R_scale * eye(ukf_trainer_object.batch_size * size(training_targets, 2));
    
            
            ukf_trainer_object.figure_handle = figure;
            
            ukf_trainer_object.first_epoch_flag = true;
            
            ukf_trainer_object.best_average_error_over_validation_samples = Inf;
            
        end
        
        function ukf_trainer_object = process_training_epoch(ukf_trainer_object)
            
            sample_indices_in_epoch = randperm(ukf_trainer_object.number_of_samples);%stocastic batches
            
            compressed_weights = weight_packer(ukf_trainer_object.ukf_trainable_network_object.weights{:});
            
            for batch_start_index = 1:ukf_trainer_object.batch_size:(ukf_trainer_object.number_of_samples-ukf_trainer_object.batch_size+1)
               
                if batch_start_index + ukf_trainer_object.batch_size - 1 <= ukf_trainer_object.number_of_samples
            
                    batch_inputs = ukf_trainer_object.training_inputs(sample_indices_in_epoch(batch_start_index:batch_start_index+ukf_trainer_object.batch_size-1), :);
                    batch_targets = ukf_trainer_object.training_targets(sample_indices_in_epoch(batch_start_index:batch_start_index+ukf_trainer_object.batch_size-1), :);
                
                else%if final batch has too few elements
                
                    batch_inputs = ukf_trainer_object.training_inputs(sample_indices_in_epoch(batch_start_index:end), :);
                    batch_targets = ukf_trainer_object.training_targets(sample_indices_in_epoch(batch_start_index:end), :);
                    number_to_complete_batch = ukf_trainer_object.batch_size - size(batch_inputs, 1);
                
                    remaining_indices = randperm(batch_start_index-1, number_to_complete_batch);
                    batch_inputs = [batch_inputs; ukf_trainer_object.training_inputs(remaining_indices, :)]; %#ok<AGROW>
                    batch_targets = [batch_targets; ukf_trainer_object.training_targets(remaining_indices, :)]; %#ok<AGROW>
                    
                end
                
                batch_targets = reshape(batch_targets',numel(batch_targets),1);
                
                measurement = @(state) reshape(cell2mat(cellfun(@(input_sample) ukf_trainer_object.measurement_maker(input_sample, state), mat2cell(batch_inputs,ones(size(batch_inputs,1),1)),'UniformOutput',false))',[],1);%transpose because samples are rows
                process = @(state) state;
                
                [compressed_weights, ukf_trainer_object.P] = ukf_fixed(process,compressed_weights, ukf_trainer_object.P, measurement, batch_targets, ukf_trainer_object.Q, ukf_trainer_object.R);
   
                if strcmp(compressed_weights, 'COVINF')%first covinf
                    if ukf_trainer_object.first_epoch_flag
                        message = 'covinf crash has occurred on first epoch';
                        disp(message);
                        
                        ukf_trainer_object = message;
                        return;
                    
                    else
                    
                        ukf_trainer_object.P = ukf_trainer_object.P_scale * eye(size(ukf_trainer_object.P,1));
                    
                        [compressed_weights, ukf_trainer_object.P] = ukf_fixed(process, compressed_weights, ukf_trainer_object.P, measurement, batch_targets, ukf_trainer_object.Q, ukf_trainer_object.R);
                        if strcmp(compressed_weights, 'COVINF')%second covinf
                            message = 'double covinf crash has occurred';
                            disp(message);
                            ukf_trainer_object = message;
                    
                        end
                    end
                end
            end
            
            ukf_trainer_object.first_epoch_flag = false;
            
            figure(ukf_trainer_object.figure_handle);
            
            new_weights = ukf_trainer_object.weight_unpacker(compressed_weights);
            
            [ukf_trainer_object, new_average_error_over_validation_samples] = ukf_trainer_object.validate(new_weights);
        
            if new_average_error_over_validation_samples < ukf_trainer_object.best_average_error_over_validation_samples
                
                ukf_trainer_object.best_weights = new_weights;
                
            end
            
            ukf_trainer_object.ukf_trainable_network_object = ukf_trainer_object.ukf_trainable_network_object.set_weights(new_weights{:});
            
            trained_network = ukf_trainer_object.ukf_trainable_network_object; %#ok<NASGU>
            save('trained_network.mat','trained_network');
        
        
        end
        
        function [ukf_trainer_object, new_average_error_over_validation_samples] = validate(ukf_trainer_object, weights)
            [ukf_trainer_object.ukf_trainable_network_object, new_average_error_over_validation_samples] = ...
            ukf_trainer_object.ukf_trainable_network_object.validate(weights);
        end
        
        
    end
        
    
    methods (Access = protected)
   
        function weight_matrix_cells = weight_unpacker( ukf_trainer_object, packed_weights_column_vector)
            
            number_of_weight_matrices = length(ukf_trainer_object.weight_matrix_dimensions);
            weight_matrix_cells = cell(1, number_of_weight_matrices);
            current_index = 1;
            for weight_matrix_index = 1:number_of_weight_matrices
                
                current_matrix_dimensions = ukf_trainer_object.weight_matrix_dimensions{weight_matrix_index};
                current_matrix_number_of_elements = prod(current_matrix_dimensions);
                
                weight_matrix_cells{weight_matrix_index} = ...
                    reshape(packed_weights_column_vector(current_index: current_index + current_matrix_number_of_elements - 1), current_matrix_dimensions);
                
                current_index = current_index + current_matrix_number_of_elements;
            end
            
        end
        %because temporary arrays cannot be indexed
        function measurement = measurement_maker(ukf_trainer_object, sample, packed_weights_column_vector)

            weight_matrix_cells = ukf_trainer_object.weight_unpacker( packed_weights_column_vector);
            measurement = ukf_trainer_object.ukf_trainable_network_object.get_prediction_with_temporary_weights(sample, weight_matrix_cells{:});

        end
        
    end
        
end
function packed_weights_column_vector = weight_packer( varargin )
            
            packed_weights_column_vector = [];
            
            for weight_matrix_index = 1:length(varargin)
                
                packed_weights_column_vector = [packed_weights_column_vector; reshape(varargin{weight_matrix_index}, [], 1)]; %#ok<AGROW>
                
            end
            
end

function [x,P]=ukf_fixed(fstate,x,P,hmeas,z,Q,R)
% UKF   Unscented Kalman Filter for nonlinear dynamic systems
% [x, P] = ukf(f,x,P,h,z,Q,R) returns state estimate, x and state covariance, P 
% for nonlinear dynamic system (for simplicity, noises are assumed as additive):
%           x_k+1 = f(x_k) + w_k
%           z_k   = h(x_k) + v_k
% where w ~ N(0,Q) meaning w is gaussian noise with covariance Q
%       v ~ N(0,R) meaning v is gaussian noise with covariance R
% Inputs:   f: function handle for f(x)
%           x: "a priori" state estimate
%           P: "a priori" estimated state covariance
%           h: fanction handle for h(x)
%           z: current measurement
%           Q: process noise covariance 
%           R: measurement noise covariance
% Output:   x: "a posteriori" state estimate
%           P: "a posteriori" state covariance
%
% Example:
%{
n=3;      %number of state
q=0.1;    %std of process 
r=0.1;    %std of measurement
Q=q^2*eye(n); % covariance of process
R=r^2;        % covariance of measurement  
f=@(x)[x(2);x(3);0.05*x(1)*(x(2)+x(3))];  % nonlinear state equations
h=@(x)x(1);                               % measurement equation
s=[0;0;1];                                % initial state
x=s+q*randn(3,1); %initial state     q     % initial state with noise
P = eye(n);                               % initial state covraiance
N=20;                                     % total dynamic steps
xV = zeros(n,N);          %estmate        % allocate memory
sV = zeros(n,N);          %actual
zV = zeros(1,N);
for k=1:N
  z = h(s) + r*randn;                     % measurments
  sV(:,k)= s;                             % save actual state
  zV(k)  = z;                             % save measurment
  [x, P] = ukf(f,x,P,h,z,Q,R);            % ekf 
  xV(:,k) = x;                            % save estimate
  s = f(s) + q*randn(3,1);                % update process 
end
for k=1:3                                 % plot results
  subplot(3,1,k)
  plot(1:N, sV(k,:), '-', 1:N, xV(k,:), '--')
end
%}
% Reference: Julier, SJ. and Uhlmann, J.K., Unscented Filtering and
% Nonlinear Estimation, Proceedings of the IEEE, Vol. 92, No. 3,
% pp.401-422, 2004. 
%
% By Yi Cao at Cranfield University, 04/01/2008
%
L=numel(x);                                 %numer of states
m=numel(z);                                 %numer of measurements
alpha=1;                                 %default, tunable
ki=3-L;                                       %default, tunable
beta=2;                                     %default, tunable
lambda=alpha^2*(L+ki)-L;                    %scaling factor
c=L+lambda;                                 %scaling factor
Wm=[lambda/c 0.5/c+zeros(1,2*L)];           %weights for means
Wc=Wm;
Wc(1)=Wc(1)+(1-alpha^2+beta);               %weights for covariance
c=sqrt(c);
X=sigmas(x,P,c);                           %sigma points around x
if strcmp(X,'COVINF')
    x = 'COVINF';
    P = 0;
    return;
end
size(X);
[x1,X1,P1,X2]=ut(fstate,X,Wm,Wc,L,Q);          %unscented transformation of process
% X1=sigmas(x1,P1,c);                         %sigma points around x1
% X2=X1-x1(:,ones(1,size(X1,2)));             %deviation of X1
[z1,Z1,P2,Z2]=ut(hmeas,X1,Wm,Wc,m,R);       %unscented transformation of measurments
P12=X2*diag(Wc)*Z2';                        %transformed cross-covariance
%size(P12)

K=P12/P2;
x=x1+K*(z-z1);                              %state update
P=P1-K*P12';                                %covariance update
end
function [y,Y,P,Y1]=ut(f,X,Wm,Wc,n,R)
%Unscented Transformation
%Input:
%        f: nonlinear map
%        X: sigma points
%       Wm: weights for mean
%       Wc: weights for covraiance
%        n: numer of outputs of f
%        R: additive covariance
%Output:
%        y: transformed mean
%        Y: transformed smapling points
%        P: transformed covariance
%       Y1: transformed deviations

L=size(X,2);
y=zeros(n,1);
Y=zeros(n,L);
parfor k=1:L
    
    Y(:,k)=f(X(:,k));       
    
    y=y+Wm(k)*Y(:,k);       
end

Y1=Y-y(:,ones(1,L));
P=Y1*diag(Wc)*Y1'+R;      
size(P);

end

function X=sigmas(x,P,c)
%Sigma points around reference point
%Inputs:
%       x: reference point
%       P: covariance
%       c: coefficient
%Output:
%       X: Sigma points
[A, p] = chol(P);
if p > 0
    [A, Flag] = covfixer(P);
    if strcmp(Flag,'COVINF')==1
        X = 'COVINF';
        return;
    end
    A = c*A';
else
    A = c*A';
end
%A = c*chol(P)';
Y = x(:,ones(1,numel(x)));
X = [x Y+A Y-A]; 
end
    
function [nsigma, varargout] = covfixer(sigma)
%COVFIXER2   - force matrix to be a valid covariance matrix
 %
% covmatrix = COVFIXER2(matrix)
 % Matrix is forced (complex conjugate) symmetric,
% positive definite and its diagonal real valued.
%
% [covmatrix, loops] = COVFIXER2(...)
 %    loops - number of rounds the positive definite fixer had to run.
%
% [covmatrix, loops, symerr] = COVFIXER2(...)
%    symerr - symmetry error matrix
 
%
% $Name:  $
% $Id: covfixer2.m,v 1.2 2004/08/18 07:52:12 paalanen Exp $
% Copyright 2003, Pekka Paalanen <pekka.paalanen@lut.fi>

% except isspd() function which is from The MathWorks Matlab mvnpdf.m.

D = size(sigma, 1);
fixrate = 0.01;
covfixmat = ones(D) + fixrate*eye(D);
loops = 0;
min_limit = eps*10;
flag = 0;
if ~all( isfinite(sigma(:))  )
    %error('covariance matrix is not finite');
    disp('Covariance Matrix is not Finite: Restarting Current Cycle')
    flag = 'COVINF';
    varargout(1) = {flag};
    nsigma = 0;
    return;
end

% Running imagfixer is not counted as covariance fixing,
% the changes are assumed to be so small.
nsigma = imagfixer(sigma);

if nargout>2
    varargout(2) = {(sigma-nsigma)};
end

while isspd(nsigma) == 0
    % covariance matrix is not positive definite
    % fix it
    loops  = loops+1;
    d = diag(nsigma);
    if any(d <= min_limit)
        % negative or zero (<eps) on the diagonal
        m = max(abs(d)) * fixrate;
        neg = min(d);
        if neg < 0
            % there is a negative component on the diagonal
            % get rid of it.
            addit = (m-neg)*eye(D);
        else
            if m < min_limit
                m = min_limit;
            end
            addit = m*eye(D);
        end
        nsigma = nsigma + addit;
    else
        % increase diagonal values by 1 percent
        nsigma = nsigma .* covfixmat;
    end
end

if nargout>1
    varargout(1) = {loops};
    %varargout(2) = {flag};
end


% ------------------
end
function [t,R] = isspd(Sigma)
%ISPDS Test if a matrix is positive definite symmetric
% T = ISPDS(SIGMA) returns a logical indicating whether the matrix SIGMA is
% square, symmetric, and positive definite, i.e., it is a valid full rank
% covariance matrix.
%
% [T,R] = ISPDS(SIGMA) returns the cholesky factor of SIGMA in R.  If SIGMA
% is not square symmetric, ISPDS returns [] in R.

%   Copyright 1993-2002 The MathWorks, Inc.
%   Revision: 1.2   Date: 2002/03/28 16:51:27

% Test for square, symmetric
% NOTE: imagfixer already enforces squareness and symmetricity,
% and fixing affects only the diagonal, so this is not necessary
%[n,m] = size(Sigma);
%if (n == m) & all(all(abs(Sigma - Sigma') < 10*eps*max(abs(diag(Sigma)))));

    % Test for positive definiteness
    [R,p] = chol(Sigma);
    if p == 0
        t = 1;
    else
        t = 0;
    end

%else
%    R = [];
%    t = 0;
%end

% ------------------
end
function nsigma = imagfixer(sigma)

% force symmetric
nsigma = sigma - (sigma - sigma')/2;
% purge imag
purge = imag(diag(nsigma));
nsigma = nsigma - diag(purge)*1i;

if max(purge) > 1e-4
    warning_wrap('gmmbayes:covfixer2:imagfixer', 'Quite big imaginary components removed from the diagonal');
end
end