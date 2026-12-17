clear all; close all; clc
addpath(genpath(pwd));


% define constant parameters - aren't necessary for code, but good to have for checking
FOV=[72.0, 101.0, 219.0];
origin=[-23.0, -194.0, 382.0];
origin = origin .* 1e-3;

% need it all in fucking separate groups
% all with dt, dx, res (including the time res)

res = [72, 101, 219, 50];             % saying 'low' etc. because can't make variable names with '.' in them
dx = [1.0, 1.0, 1.0].*1e-3;       % Convert back to correct format. cheart-image.out works in the units of the mesh, so dx given in mm
t_step = 20;
dt = t_step/1000;                       % convert step size into milliseconds

P = zeros(res);
V = zeros([3, res]);
mask = zeros(res);

% loop through binary images
for k = ["0.5", "0.75", "1.0", "1.25", "1.5"]
    iter = 1;
    filepath_in = "high_fluid/coarse_images/results5_" + k;
    for i = 0:t_step:980

        % PRESSURE
        Pres1_name = filepath_in + "/images" + num2str(i) + ".m.Pres1.bin";
        fid = fopen(Pres1_name);
        Pres1 = fread(fid,inf,'*double','n');
        fclose(fid);
        Pres1 = reshape(Pres1, res(1:3));
        P(:,:,:,iter) = Pres1; % Keeping in Pascals

        % VELOCITY
        fid = fopen(filepath_in + "/images" + num2str(i) + ".m.Vel1.bin");
        Vel1 = fread(fid,inf,'*double','n');
        fclose(fid);
        Vel1 = reshape(Vel1, res(1:3)) .* 0.001; % Convert to m/s from mm/s
        V(1,:,:,:,iter) = Vel1;

        fid = fopen(filepath_in + "/images" + num2str(i) + ".m.Vel2.bin");
        Vel2 = fread(fid,inf,'*double','n');
        fclose(fid);
        Vel2 = reshape(Vel2, res(1:3)) .* 0.001; % Convert to m/s from mm/s
        V(2,:,:,:,iter) = Vel2;

        fid = fopen(filepath_in + "/images" + num2str(i) + ".m.Vel3.bin");
        Vel3 = fread(fid,inf,'*double','n');
        fclose(fid);
        Vel3 = reshape(Vel3, res(1:3)) .* 0.001; % Convert to m/s from mm/s
        V(3,:,:,:,iter) = Vel3;

        % MASK, which should change over time
        fid = fopen(filepath_in + "/images" + num2str(i) + ".m.Mask.bin");
        Mask1 = fread(fid,inf,'*double','n');
        fclose(fid);
        mask = reshape(Mask1, res(1:3));
        mask(:,:,:,iter) = mask;

        disp(k)
        disp(iter*20)
        iter = iter + 1;
    end

    save(filepath_in + "/full_image_series_" + k + ".mat", 'P', 'V', 'mask', 'dt', 'dx', 'res', 'origin', '-v7.3')

end
